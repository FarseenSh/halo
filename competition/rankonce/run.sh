PYTHONPATH=. python - <<'RANKONCE'
"""Single GPU Halo teacher-distillation step measurement. Executable from stdin on either checkout."""

import hashlib
import json
import math
import os
import tempfile
import time
import unicodedata

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from halo.configs.distillation import TeacherDistillationConfig
from halo.data.token_alignment import align_byte_spans, resolve_unicode_form, token_byte_spans
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer

SEED = 728
STUDENT = ("LiquidAI/LFM2.5-1.2B-Instruct", "b9d816ab510f9a28dca37cb182e9da8b0226e13c")
TEACHER = ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554")
DATA = ("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9")
WARM, STEPS = 4, 16
torch.use_deterministic_algorithms(True)
set_seed(SEED)
assert torch.cuda.is_available()
source = hf_hub_download(DATA[0], DATA[1], repo_type="dataset", revision=DATA[2])
docs = next(pq.ParquetFile(source).iter_batches(batch_size=WARM + STEPS, columns=["text"])).column(0).to_pylist()
assert len(docs) == WARM + STEPS
tokens = [AutoTokenizer.from_pretrained(name, revision=rev) for name, rev in (STUDENT, TEACHER)]
form = resolve_unicode_form(*tokens)


def example(raw):
    text = unicodedata.normalize(form, raw) if form else raw
    enc = [tok(text, add_special_tokens=False, return_offsets_mapping=True) for tok in tokens]
    spans = [token_byte_spans(t, e.input_ids, e.offset_mapping, text) for t, e in zip(tokens, enc, strict=True)]
    group_ids = align_byte_spans(*spans)
    x, y = [torch.tensor([e.input_ids], dtype=torch.long) for e in enc]
    assert min(x.numel(), y.numel()) > 1
    return {
        "input_ids": x,
        "attention_mask": torch.ones_like(x),
        "labels": x.clone(),
        "teacher_input_ids": y,
        "teacher_attention_mask": torch.ones_like(y),
        "student_group_ids": torch.tensor([group_ids[0]]),
        "teacher_group_ids": torch.tensor([group_ids[1]]),
    }


def model(spec):
    return AutoModelForCausalLM.from_pretrained(
        spec[0], revision=spec[1], dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()


def measure(trainer, batches, optimizer):
    digest = hashlib.sha256()
    for batch in batches:
        for key, value in sorted(batch.items()):
            digest.update(key.encode())
            digest.update(value.numpy().tobytes())
    count = sum(b["input_ids"].numel() - 1 for b in batches[WARM:])
    batches = [{k: v.cuda() for k, v in b.items()} for b in batches]
    scores, norms = [], []
    trainer.model.train()
    for i, batch in enumerate(batches):
        if i == WARM:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = trainer.compute_loss(trainer.model, dict(batch))
        loss.backward()
        norms.append(torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 1.0).detach())
        optimizer.step()
        scores.append(loss.detach())
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    values, gradients = torch.stack(scores).tolist(), torch.stack(norms).tolist()
    assert all(math.isfinite(v) for v in values + gradients) and min(gradients) > 0
    updates = hashlib.sha256()
    for p in trainer.model.parameters():
        if p.requires_grad:
            updates.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return dict(
        adapter_sha256=updates.hexdigest(),
        targets_by_step=[b["input_ids"].numel() - 1 for b in batches],
        tokens=count,
        seconds=seconds,
        tokens_s=count / seconds,
        peak_bytes=peak,
        loss=values,
        grad_norm=gradients,
        batch_sha256=digest.hexdigest(),
    )


with tempfile.TemporaryDirectory() as scratch:
    student, teacher = model(STUDENT), model(TEACHER)
    conf = TeacherDistillationConfig(
        output_dir=scratch,
        report_to="none",
        seed=SEED,
        bf16=True,
        per_device_train_batch_size=1,
        distill_loss="uld",
        distill_alpha=0.5,
        distill_temperature=1.0,
        use_chunked_distillation_loss=True,
        max_length=8192,
        gradient_checkpointing=False,
        save_strategy="no",
    )
    adapter = LoraConfig(
        r=16, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
    )
    examples = {str(limit): [example(row[:limit]) for row in docs] for limit in (1024, 6144)}
    trainer = DistributedTeacherDistillationTrainer(
        student_model=student,
        teacher_model=teacher,
        teacher_tokenizer=tokens[1],
        processing_class=tokens[0],
        args=conf,
        parallelism_config=ParallelismConfig(),
        peft_config=adapter,
        train_dataset=examples["1024"],
    )
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    assert params
    initial = [p.detach().clone() for p in params]
    points = {}
    for label, batches in examples.items():
        set_seed(SEED)
        with torch.no_grad():
            for p, initial_value in zip(params, initial, strict=True):
                p.copy_(initial_value)
        opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.01, fused=True)
        points[label] = measure(trainer, batches, opt)
        del opt
    result = dict(
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        seed=SEED,
        points=points,
        student=STUDENT,
        teacher=TEACHER,
        data=DATA,
        warm=WARM,
        steps=STEPS,
        vocab=list(map(len, tokens)),
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    print("RANKONCE_RESULT " + json.dumps(result, allow_nan=False), flush=True)
RANKONCE
