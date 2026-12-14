"""Replay Unicode Emoji 16.0 byte boundaries against ordinary autograd. No model weights, no timing."""

import hashlib
import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

import torch
from transformers import AutoTokenizer

from halo.data.token_alignment import (
    align_byte_spans,
    resolve_unicode_form,
    token_byte_spans,
)
from halo.trainers.distillation.uld import (
    aligned_group_terms,
    resolve_aligned_groups,
    uld_terms,
)

SOURCE = "https://www.unicode.org/Public/emoji/16.0/emoji-test.txt"
DIGEST = "9f7347c803e83fe35ee42a63e4ef01f57b821feb74c8df0249b8315417db05f6"
TOKENIZERS = [
    ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
]


def inputs():
    if len(sys.argv) == 2:
        codepoints = Path(sys.argv[1]).read_bytes()
    else:
        with urllib.request.urlopen(SOURCE, timeout=45) as stream:
            lines = stream.read().decode().splitlines()
        codepoints = "".join(s.split(";")[0].strip() + "\n" for s in lines if re.match(r"^[0-9A-F]+ ", s)).encode()
    if hashlib.sha256(codepoints).hexdigest() != DIGEST:
        raise ValueError("Unicode input or ordering changed")
    return ["a" + "".join(chr(int(x, 16)) for x in line.split()) + "z" for line in codepoints.splitlines()]


def padded(rows, fill):
    return torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in rows], batch_first=True, padding_value=fill)


def check_batch(examples, reverse=False):
    if reverse:
        examples = [(y, x, b, a) for x, y, a, b in examples]
    student, teacher, sg, tg = zip(*examples, strict=True)
    # Compact each batch's observed token IDs injectively. Only the split pattern is under test.
    x, y = (torch.unique(padded(rows, -1), return_inverse=True)[1] for rows in (student, teacher))
    groups = resolve_aligned_groups(padded(sg, -1), padded(tg, -1), x, y, padded(student, -1)[:, 1:] != -1)
    a, b = groups.student, groups.teacher
    sw, tw = (509, 521) if reverse else (521, 509)
    assert x.max() < sw and y.max() < tw
    logits = torch.randn(len(a.rows), sw, requires_grad=True)
    target = torch.randn(len(b.rows), tw)
    weights = torch.linspace(-1, 1, groups.count).unsqueeze(-1)

    def evaluate(compare):
        project = torch.nn.Identity()
        loss = aligned_group_terms(project, [logits], project, [target], groups, compare, 1.0, chunk_rows=83)
        grad = torch.autograd.grad(loss, logits, grad_outputs=weights)[0]
        return loss.detach(), grad

    ordinary = evaluate(lambda u, v: uld_terms(u, v))
    packed = evaluate(uld_terms)
    for old, new in zip(ordinary, packed, strict=True):
        torch.testing.assert_close(new, old, rtol=0, atol=0)
    return groups.count, len(a.token_ids), len(b.token_ids)


def main():
    torch.manual_seed(728)
    torch.set_num_threads(1)
    tokenizers = [AutoTokenizer.from_pretrained(name, revision=rev) for name, rev in TOKENIZERS]
    norm = resolve_unicode_form(*tokenizers)
    examples = []
    splits = 0
    for text in inputs():
        if norm:
            text = unicodedata.normalize(norm, text)
        codes = [t(text, add_special_tokens=False, return_offsets_mapping=True) for t in tokenizers]
        spans = [
            token_byte_spans(t, c.input_ids, c.offset_mapping, text) for t, c in zip(tokenizers, codes, strict=True)
        ]
        splits += int(spans[0] != spans[1])
        examples.append((codes[0].input_ids, codes[1].input_ids, *align_byte_spans(*spans)))
    totals = [check_batch(examples[i : i + 16]) for i in range(0, len(examples), 16)]
    groups, earlier_s, earlier_t = map(sum, zip(*totals, strict=True))
    swapped = [check_batch(examples[i : i + 16], reverse=True) for i in range(0, len(examples), 16)]
    assert list(map(sum, zip(*swapped, strict=True))) == [groups, earlier_t, earlier_s]
    sys.stdout.write(
        json.dumps(
            {
                "source": SOURCE,
                "codepoints_sha256": DIGEST,
                "tokenizers": TOKENIZERS,
                "seed": 728,
                "examples": len(examples),
                "different_spans": splits,
                "groups": groups,
                "directions": 2,
                "earlier_student": earlier_s,
                "earlier_teacher": earlier_t,
                "batches": len(totals),
                "synthetic_widths": [521, 509],
                "loss_and_gradient_exact": True,
                "torch": torch.__version__,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
