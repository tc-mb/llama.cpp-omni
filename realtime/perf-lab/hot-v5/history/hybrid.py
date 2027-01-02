#!/usr/bin/env python3
"""Sensitivity of an offline static hot set to fully resident deep layers."""
import argparse
import csv
import numpy as np
from replay import HERE, ROUTES, WIDTH, LAYERS, evaluate, load, save, target

def main():
    args = argparse.ArgumentParser()
    args.add_argument("--routes", type=type(HERE), default=ROUTES)
    opts = args.parse_args()
    with (HERE / "prior.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all(int(row["layer"])*WIDTH + int(row["expert"]) == i for i, row in enumerate(rows))
    size = np.array([int(row["bytes"]) for row in rows])
    prior = np.array([int(row["hits"])/int(row["tokens"]) for row in rows])
    test = [f for i in range(100,128) for f in load(opts.routes,i)]
    results = []
    for count in range(14):
        score = prior.copy()
        start = (LAYERS - count)*WIDTH
        score[start:] = 10
        initial, _ = target(score, size)
        assert initial[start:].all()
        result, _ = evaluate(test, size, prior, initial, "hybrid", 0, False)
        results.append(dict(full_gpu_layers=count, **result))
        print(count, *(round(result[k],2) for k in ("mean_residents","prefill_gpu_pct","single_gpu_pct","prefill_cpu_layers_per_batch","single_cpu_layers_per_batch")))
    save("hybrid.csv",results)
if __name__=="__main__":
    main()
