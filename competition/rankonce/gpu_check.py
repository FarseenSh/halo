"""Check the candidate against Halo's original comparison with identical CUDA inputs."""

import json
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from halo.trainers.distillation.uld import AlignedGroups, GroupSide, aligned_group_terms, uld_terms


class SortCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket == torch.ops.aten.sort:
            self.calls += 1
        return func(*args, **(kwargs or {}))


def side(count, earlier):
    rows = torch.arange(count + earlier, device="cuda")
    return GroupSide(torch.zeros_like(rows), rows, rows[:earlier], rows[:earlier])


def check(student_width, teacher_width, dtype):
    n = 23
    groups = AlignedGroups(side(n, 7), side(n, 4), n, torch.tensor(n + 7, device="cuda"))
    x = torch.randn(n + 7, student_width, device="cuda", dtype=dtype)
    y = torch.randn(n + 4, teacher_width, device="cuda", dtype=dtype)
    x[0].zero_()
    y[0].zero_()
    x[1, ::2] = -torch.inf
    x[2, 0] = 150
    weights = torch.linspace(-2.0, 1.0, n, device="cuda").unsqueeze(-1)
    outputs = []
    calls = []
    for fn in (lambda a, b: uld_terms(a, b), uld_terms):
        z = x.detach().requires_grad_()
        with SortCounter() as counter:
            loss = aligned_group_terms(
                torch.nn.Identity(), [z], torch.nn.Identity(), [y], groups, fn, 1.0, chunk_rows=8
            )
            grad = torch.autograd.grad(loss, z, grad_outputs=weights)[0]
        outputs.append((loss.detach(), grad))
        calls.append(counter.calls)
    for baseline, current in zip(*outputs, strict=True):
        torch.testing.assert_close(current, baseline, rtol=0, atol=0)
    assert calls == [12, 6], calls
    return {"widths": [student_width, teacher_width], "dtype": str(dtype), "sort_calls": calls, "exact": True}


torch.manual_seed(728)
cases = [
    check(a, b, d) for a, b in [(11, 11), (65536, 151669), (151669, 65536)] for d in [torch.float32, torch.bfloat16]
]
sys.stdout.write("RANKONCE_CHECK " + json.dumps(cases) + "\n")
