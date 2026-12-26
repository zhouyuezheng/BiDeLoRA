import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

SCALES = json.loads(Path(__file__).with_name("config.json").read_bytes())["evaluation"]["scales"]


def valid(b):
    return len(b) == 4 and all(math.isfinite(v) for v in b) and b[2] > b[0] and b[3] > b[1]


def norm(category):
    return category.strip().lower()


def f1(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    total = 2 * tp + fp + fn
    return 2 * tp / total if total else 0.


def counts(boxes, gt, scope, scales):
    pred = [(norm(c), box) for c, items in boxes.items() for box in items if valid(box)]
    n, m = len(pred), len(gt)
    tp = 0
    if n and m:
        b = np.asarray([box for _, box in pred], dtype=float)
        g = np.asarray([x["bbox"] for x in gt], dtype=float)
        distance = np.sqrt(((b[:, None, :] - g[None, :, :]) ** 2).sum(2) / 2)
        if scope == "Ltest":
            scale = scales["ship"]
        else:
            scale = np.asarray([scales[norm(x["category"])] for x in gt], dtype=float)
            if not np.all(np.isfinite(scale) & (scale > 0)):
                raise ValueError("Invalid NWD scale")
        mask = np.exp(-distance / scale) >= 0.5
        if scope == "SDS":
            mask &= np.equal.outer([c for c, _ in pred], [norm(x["category"]) for x in gt])
        tp = int(np.count_nonzero(maximum_bipartite_matching(csr_matrix(mask), perm_type="column") >= 0))
    return dict(tp=tp, fp=n-tp, fn=m-tp)


def evaluate(datasets, predictions, *, details=False, protocol_sha256=None):
    index = {}
    run = None
    legacy = False
    totals = {domain: Counter(tp=0, fp=0, fn=0) for domain in ("Ltest", "ShipRS", "SDS")}
    for scope in totals:
        data = datasets[scope]
        if data.get("scales", SCALES[scope]) != SCALES[scope]:
            raise ValueError(f"Unexpected NWD scales for {scope}")
        if data["categories"] != list(SCALES[scope]):
            raise ValueError(f"Unexpected query categories for {scope}")
        rows = datasets[scope]["rows"]
        if not rows:
            raise ValueError(scope)
        for row in rows:
            key = (scope, row["id"])
            if key in index:
                raise ValueError(key)
            index[key] = row
    for record in predictions:
        if record.get("run") is not None:
            if legacy:
                raise ValueError("Mixed legacy and tagged predictions")
            if run is None:
                run = record["run"]
            if run != record["run"]:
                raise ValueError("Mixed prediction settings")
            if protocol_sha256 and run.get("protocol_sha256") != protocol_sha256:
                raise ValueError("Prediction protocol mismatch")
        elif details or run is not None:
            raise ValueError("Run metadata required for --out. Omit --out for legacy predictions.")
        else:
            legacy = True
        scope = record["scope"]
        key = (scope, record["id"])
        if key not in index:
            raise ValueError(key)
        gt = index.pop(key)["gt"]
        totals[scope].update(counts(record["boxes"], gt, scope, SCALES[scope]))
    if index:
        raise ValueError(f"Missing predictions for {len(index)} images")
    scores = {d: 100 * f1(c) for d, c in totals.items()}
    scores["mean"] = mean(scores.values())
    if details:
        images = {d: len(datasets[d]["rows"]) for d in totals}
        return dict(run=run, images=images, counts=totals, **scores)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    protocol = args.protocol.read_bytes()
    datasets = json.loads(protocol)["datasets"]
    with args.predictions.open(encoding="utf8") as f:
        result = evaluate(datasets, map(json.loads, f), details=bool(args.out),
                          protocol_sha256=hashlib.sha256(protocol).hexdigest())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as f:
            print(json.dumps(result, indent=2), file=f)
    print(json.dumps({k: result[k] for k in (*SCALES, "mean")}, indent=2))
