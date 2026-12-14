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

A single H100 processed 2619.59 → 2892.41 student targets/s with deterministic algorithms enabled on both sides. Step losses, gradient norms and final LoRA hashes matched at each input cap.

| FineWeb-Edu prefix limit | Base targets/s | RankOnce targets/s |
|---|---:|---:|
| 1024 characters, batch 1 | 1855.51 | 1940.74 |
| 6144 characters, batch 1 | 3698.29 | 4310.75 |

Four paired restarts per side in one allocation with alternating order. Batch 1, seed 728, LoRA rank 16 on q_proj and v_proj, bf16 SDPA, ULD and cross-entropy weighted equally. Each point uses four warmup and sixteen timed AdamW steps. Student next-token targets per second include both forwards, loss, backward, clipping and update. Geometric mean of the two point medians. Time excludes loading and byte alignment. GPU synchronization bounds each timing interval. The headline uses only the deterministic H100 comparison. The other GPU runs and the original H100 run are separate checks. Final adapter hashes were computed outside the timed interval for deterministic runs. The longer inputs gained on every GPU. Short inputs slowed down on B300. [All comparisons](rankonce/summary.json)

## Reproduce

From the Halo 1.3.1 image, run `bash competition/rankonce/run.sh` at the checkout root. The manifest embeds the entire command for a clean base too. Run `python competition/rankonce/audit.py` to recompute the summaries offline.

## Reuse and limits

The change builds on Halo, PyTorch checkpointing and [Universal Logit Distillation](https://arxiv.org/abs/2402.12030). The writeup lists the pinned inputs and Unicode test data. Extra retained memory is one byte per four student vocabulary entries per compared group. The benefit depends on how much of the step goes to sorting. This experiment covers one GPU at a time, with a frozen teacher and a LoRA student. It does not establish multi-node behavior or downstream quality. Two tensor-parallel trainer tests hit the same port allocation error on both trees before model execution. The conventions rerun reported 26 failed, 756 passed, 4 skipped, 19 errors. See validation.json for the affected tests.

## Acknowledgment

- Rules read and accepted by: @FarseenSh, 2026-12-14
