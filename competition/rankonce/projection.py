"""Synthetic ULD diagnostic. Isolate both vocabulary projections, group merging and the student gradient."""

import json
import statistics
import sys
import time

import torch
from torch.nn import functional as F

from halo.trainers.distillation.uld import (
    AlignedGroups,
    GroupSide,
    aligned_group_terms,
    resolve_aligned_chunk_rows,
    uld_terms,
)


def side(n, earlier, width):
    rows = torch.arange(n + earlier, device="cuda")
    return GroupSide(torch.zeros_like(rows), rows, rows[:earlier] % width, rows[:earlier])


def point(n, student_width, teacher_width):
    earlier = n // 8
    groups = AlignedGroups(
        side(n, earlier, student_width), side(n, earlier, teacher_width), n, torch.tensor(n + earlier, device="cuda")
    )
    student, teacher = [torch.randn(n + earlier, width, device="cuda", dtype=torch.bfloat16) for width in [2048, 2560]]
    wh, wt = [
        torch.randn(vocab, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
        for vocab, hidden in [(student_width, 2048), (teacher_width, 2560)]
    ]
    student.requires_grad_(True)
    weights = torch.linspace(-1, 1, n, device="cuda").unsqueeze(-1)
    chunks = resolve_aligned_chunk_rows((student_width, teacher_width))

    def step(comparison):
        loss = aligned_group_terms(
            lambda x: F.linear(x, wh),
            [student],
            lambda y: F.linear(y, wt),
            [teacher],
            groups,
            comparison,
            1.0,
            chunk_rows=chunks,
        )
        return loss.detach(), torch.autograd.grad(loss, student, grad_outputs=weights)[0]

    def generic(a, b):
        return uld_terms(a, b)

    paths = {"checkpoint": generic, "packed": uld_terms}
    for before, after in zip(step(generic), step(uld_terms), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    times = {k: [] for k in paths}
    peak = {k: [] for k in paths}
    for trial in range(8):
        for name in paths if trial % 2 == 0 else reversed(paths):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            idle = torch.cuda.memory_allocated()
            start = time.perf_counter()
            for _ in range(4):
                step(paths[name])
            torch.cuda.synchronize()
            duration = time.perf_counter() - start
            if trial >= 2:
                times[name].append(duration * 1000 / 4)
                peak[name].append(torch.cuda.max_memory_allocated() - idle)
    return {
        "groups": n,
        "earlier_each": earlier,
        "student": student_width,
        "teacher": teacher_width,
        "chunk": chunks,
        "exact": True,
        "ms": times,
        "peak_extra_bytes": peak,
        "ratio": statistics.median(times["checkpoint"]) / statistics.median(times["packed"]),
    }


torch.manual_seed(728)
results = [point(n, a, b) for a, b in [(64402, 151669), (151669, 64402)] for n in (64, 512, 2048)]
sys.stdout.write(
    json.dumps({"device": torch.cuda.get_device_name(), "torch": torch.__version__, "seed": 728, "points": results})
    + "\n"
)
