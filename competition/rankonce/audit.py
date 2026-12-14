"""Offline verification of every measured training pair, using only the standard library."""

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def validate(job):
    records = {(r["iteration"], r["side"]): r for r in job["runs"]}
    keys = {(i, s) for i in range(4) for s in ["base", "candidate"]}
    require(len(job["runs"]) == 8 and records.keys() == keys, "missing or duplicated launch")
    require(len(job["checks"]["cuda"]) == 6, "CUDA cases")
    require(all(t["exact"] and t["sort_calls"] == [12, 6] for t in job["checks"]["cuda"]), "CUDA equivalence")
    fields = ["gpu", "base", "elapsed_s"]
    result = {k: job[k] for k in fields}
    result["points"] = []
    first = records[0, "base"]
    for r in records.values():
        require(job["gpu"] in r["device"], "hardware")
        require((r["seed"], r["steps"], r["warm"]) == (728, 16, 4), "measurement protocol")
        require(set(r["points"]) == {"1024", "6144"}, "prefix limits")
        for k in ("student", "teacher", "data", "torch", "vocab"):
            require(first[k] == r[k], f"changed {k}")
    result["deterministic"] = all(r.get("deterministic", False) for r in records.values())
    for limit in ["1024", "6144"]:
        base, head = [[records[i, s]["points"][limit] for i in range(4)] for s in ("base", "candidate")]
        rows = base + head
        require(len({(r["batch_sha256"], r["tokens"]) for r in rows}) == 1, "inputs")
        for r in rows:
            require(r["seconds"] > 0 and r["tokens"] > 0, "token count or time")
            require(math.isclose(r["tokens"] / r["seconds"], r["tokens_s"], rel_tol=1e-10), "throughput")
            if "targets_by_step" in r:
                require(sum(r["targets_by_step"][4:]) == r["tokens"], "target count")
            for k in ["loss", "grad_norm"]:
                require(len(r[k]) == 20 and all(math.isfinite(v) for v in r[k]), k)
        gaps = {}
        for k in ["loss", "grad_norm"]:
            gaps[k] = max(abs(a - b) for x, y in zip(base, head, strict=True) for a, b in zip(x[k], y[k], strict=True))
        loss_means = [statistics.mean(v for r in side for v in r["loss"][1:]) for side in [base, head]]
        point = {
            "label": f"{limit} characters, batch 1",
            "gaps": gaps,
            "mean_loss": loss_means,
            "relative_mean_gap": abs(loss_means[1] / loss_means[0] - 1),
            "baseline": statistics.median(r["tokens_s"] for r in base),
            "value": statistics.median(r["tokens_s"] for r in head),
            "peak_bytes": [max(r["peak_bytes"] for r in side) for side in (base, head)],
            "paired_ratios": [b["tokens_s"] / a["tokens_s"] for a, b in zip(base, head, strict=True)],
            "identical_adapters": len({r["adapter_sha256"] for r in rows}) == 1
            if all("adapter_sha256" in r for r in rows)
            else None,
        }
        point["speedup"] = point["value"] / point["baseline"]
        require(point["relative_mean_gap"] <= 0.005, "loss mean drift over 0.5%")
        for j in range(20):
            reference = [r["loss"][j] for r in base]
            minimum, maximum = min(reference), max(reference)
            margin = max(
                statistics.median(reference) * (0.01 if j == 0 else 0.05), (maximum - minimum) * (2 if j <= 1 else 35)
            )
            require(all(minimum - margin <= r["loss"][j] <= maximum + margin for r in head), "step loss drift")
        result["points"].append(point)
    for k in ["baseline", "value"]:
        result[k] = statistics.geometric_mean(p[k] for p in result["points"])
    result["speedup"] = result["value"] / result["baseline"]
    return result


def main():
    folder = Path(__file__).resolve().parent
    files = sorted(folder.glob("*-*.json"))
    require(files, "missing training logs")
    for path in files:
        job = json.loads(path.read_text())
        if "runs" not in job:
            continue
        output = validate(job)
        if output["deterministic"]:
            require(not job.get("error"), "incomplete job")
        root = folder.parents[1]
        for name in (
            "halo/trainers/distillation/uld.py",
            "tests/cpu/trainers/test_uld_distillation.py",
            "agent-docs/training-methods/distillation/teacher-distillation.md",
            "measure.py",
        ):
            if name == "measure.py":
                script = folder / "initial.sh"
                if output["deterministic"] or not script.exists():
                    script = folder / "run.sh"
                source = script.read_text().split("\n", 1)[1].removesuffix("RANKONCE\n").encode()
            else:
                source = (root / name).read_bytes()
            require(hashlib.sha256(source).hexdigest() == job["files"][name], f"file mismatch in {name}")
        summary = next(s for s in json.loads((folder / "summary.json").read_text()) if s["file"] == path.name)
        for metric in ("baseline", "value", "speedup"):
            require(math.isclose(summary[metric], output[metric], rel_tol=1e-12), "summary mismatch")
        sys.stdout.write(path.name + "\n" + json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
