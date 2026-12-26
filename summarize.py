import argparse
import json
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_bytes())
DOMAINS = CONFIG["evaluation"]["test"]


def summarize(records):
    rows = {}
    protocols = set()
    training = CONFIG["training"]
    for record in records:
        run = record["run"]
        seed = run["seed"]
        if seed is not None and type(seed) is not int:
            raise ValueError(f"Invalid seed: {seed}")
        if seed in rows:
            raise ValueError("Duplicate frozen model" if seed is None else f"Duplicate seed: {seed}")
        if run["recover"] is not False or record["images"] != DOMAINS:
            raise ValueError("Expected complete pre-recovery results")
        protocol = run.get("protocol_sha256")
        if not isinstance(protocol, str) or not protocol:
            raise ValueError("Missing evaluation protocol")
        protocols.add(protocol)
        settings = (run["method"], run["checkpoint_step"], run["base_lr"], run["schedule_steps"], run["strength"])
        expected = ("frozen", 0, None, None, None) if seed is None else (
            "BiDeLoRA", training["checkpoint_step"], training["base_lr"],
            training["schedule_steps"], CONFIG["evaluation"]["strength"])
        if settings != expected:
            raise ValueError(f"Unexpected settings for {seed}: {settings}")
        scores = []
        for d in DOMAINS:
            tp, fp, fn = (record["counts"][d][k] for k in ("tp", "fp", "fn"))
            if any(type(n) is not int or n < 0 for n in (tp, fp, fn)) or not tp + fn:
                raise ValueError(f"Invalid counts for {seed}, {d}")
            scores.append(100 * (2 * tp / (2 * tp + fp + fn)))
        scores.append(mean(scores))
        if any(not math.isclose(v, record[d], abs_tol=1e-12, rel_tol=0)
               for v, d in zip(scores, (*DOMAINS, "mean"))):
            raise ValueError(f"Scores do not match counts for {seed}")
        rows[seed] = scores
    if len(protocols) != 1:
        raise ValueError("Expected a single evaluation protocol")
    base = rows.pop(None, None)
    return base, rows


def report(base, runs):
    width = max([18] + [len(f"Delta {seed} (pp)") for seed in runs])

    def row(label, values):
        print(f"{label:<{width}}", *(f"{v:10.4f}" for v in values))

    print(f"{'F1 (%)':<{width}}", *(f"{d:>10}" for d in (*DOMAINS, "mean")))
    if base is not None:
        row("Frozen", base)
    for seed, scores in runs.items():
        row(f"BiDeLoRA {seed}", scores)
    if len(runs) > 1:
        row("BiDeLoRA mean", map(mean, zip(*runs.values())))
    if base is None:
        return
    deltas = []
    for seed, scores in runs.items():
        delta = [x - y for x, y in zip(scores, base)]
        row(f"Delta {seed} (pp)", delta)
        deltas.append(delta)
    if len(deltas) > 1:
        for label, fn in (("Mean", mean), ("Min", min), ("Max", max)):
            row(label + " delta (pp)", map(fn, zip(*deltas)))
        wins = [f"{sum(v > 0 for v in col)}/{len(runs)}" for col in zip(*deltas)]
        print(f"{'Runs above base':<{width}}", *(f"{value:>10}" for value in wins))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarise M1 scores from evaluate.py.")
    parser.add_argument("scores", nargs="+", type=Path, metavar="scores.json",
                        help="One file per seed. Include the frozen model for comparisons.")
    args = parser.parse_args()
    try:
        base, runs = summarize(json.loads(p.read_bytes()) for p in args.scores)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    report(base, runs)
