# RankOnce — sort once for cross-tokenizer distillation

## Track

- Track: opt-hf · Category: other · Partner tracks: modal, firecrawl
- Model: LiquidAI/LFM2.5-1.2B-Instruct · Teacher: Qwen/Qwen3-4B-Instruct-2507
- Team lead: @FarseenSh
- Branch of the public fork that holds the final code: work
- [Writeup and measurements](https://huggingface.co/spaces/Farseen0/halo-rankonce)

## What changed and why

Halo checkpoints the sorted probability loss, so backward sorts the student and frozen teacher again. I moved both sorts outside the checkpoint. Each student probability keeps the sign of its difference from the teacher at the same rank. Scattering through the actual permutation preserves ties. Four signs fit in one byte. Backward replays the student projection and uses those signs, skipping the teacher’s final-token projection.

## Result

A single H100 processed 1453.88 → 1482.42 student targets/s, taking the geometric mean across both input limits. The short-input traces matched exactly. Long-input losses varied across baseline restarts and between versions. The logs give every step.

| FineWeb-Edu prefix limit | Base targets/s | RankOnce targets/s |
|---|---:|---:|
| 1024 characters, batch 1 | 893.61 | 887.83 |
| 6144 characters, batch 1 | 2365.43 | 2475.22 |

Four paired restarts per side in one allocation with alternating order. Batch 1, seed 728, LoRA rank 16 on q_proj and v_proj, bf16 SDPA, ULD and cross-entropy weighted equally. Each point uses four warmup and sixteen timed AdamW steps. Student next-token targets per second include both forwards, loss, backward, clipping and update. Geometric mean of the two point medians. Time excludes loading and byte alignment. GPU synchronization bounds each timing interval. Default SDPA algorithm selection.

## Reproduce

From the Halo 1.3.1 image, run `bash competition/rankonce/run.sh` at the checkout root. The manifest embeds the entire command for a clean base too. Run `python competition/rankonce/audit.py` to recompute the summaries offline.

## Reuse and limits

The change builds on Halo, PyTorch checkpointing and [Universal Logit Distillation](https://arxiv.org/abs/2402.12030). The writeup lists the pinned inputs and Unicode test data. Extra retained memory is one byte per four student vocabulary entries per compared group. The benefit depends on how much of the step goes to sorting. This experiment covers one GPU at a time, with a frozen teacher and a LoRA student. It does not establish multi-node behavior or downstream quality. The first H100 run completed all timing pairs. Its two ancillary TP tests stopped at Modal’s port range before model execution. The conventions run reached its 160 s limit. Two uncached tokenizer tests skipped.

## Acknowledgment

- Rules read and accepted by: @FarseenSh, 2026-12-14
