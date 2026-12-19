"""Benchmark: independent sampling vs masked refinement (Phase 5).

Uses precomputed library probs (ProteinMPNN unconditional, assets/library/
*.npz: keys include probs Lx20, ca Lx3, neigh neighbour counts, nums) and
scores every design under the ORIGINAL probs + CA neighbour graph.
Control: position-shuffled probs (rows permuted) -- a sampler that merely
exploits its own scoring would still look good; a real signal should
collapse under shuffling when scored on the original probs.

This measures agreement with the input probs and with the heuristic
neighbour potential only.  It does NOT measure folding validity: no
structure is predicted for any design.

Run: python3 streamlit_app/benchmark_design_engine.py [--n 40]
"""
import argparse
import json
import os
import time

import numpy as np

import design_engine as de

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "assets", "library")
PROTEINS = ["P00698", "P02144", "P69905", "P42212", "P62979"]


def load(accession):
    index = json.load(open(os.path.join(LIB, "index.json")))
    meta = next(m for m in index if m["accession"] == accession)
    with np.load(os.path.join(LIB, meta["file"]), allow_pickle=False) as z:
        keys = sorted(z.files)
        probs = z["probs"].astype(float)
        ca = z["ca"].astype(float)
        neigh = z["neigh"].astype(float)
    return meta, keys, probs, ca, neigh


def summarise(designs, wt, probs, graph, burial, fixed, runtime):
    rows = de.score_designs(designs, wt, probs, graph=graph, burial=burial)
    ident = np.array([r["identity"] for r in rows])
    fixed_ok = np.mean([[d[i] == wt[i] for i in fixed] for d in designs]) \
        if fixed else 1.0
    return dict(
        n=len(designs),
        mean_logp=float(np.mean([r["mean_logp"] for r in rows])),
        identity_mean=float(ident.mean()), identity_sd=float(ident.std()),
        identity_min=float(ident.min()), identity_max=float(ident.max()),
        pairwise_identity=de.pairwise_identity(designs),
        neighbour_compatibility=float(np.mean(
            [r["neighbour_compatibility"] for r in rows])),
        proxy=float(np.mean([r["self_consistency_proxy"] for r in rows])),
        fixed_compliance=float(fixed_ok),
        runtime_s=runtime, runtime_per_design_s=runtime / len(designs),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=37)
    args = ap.parse_args()

    results = {}
    for acc in PROTEINS:
        meta, keys, probs, ca, neigh = load(acc)
        wt = meta["sequence"]
        assert probs.shape == (len(wt), 20), (acc, probs.shape, len(wt))
        graph = de.neighbour_graph(ca=ca)
        fixed = list(range(0, len(wt), 17))
        rng = np.random.default_rng(args.seed)
        shuffled = probs[rng.permutation(len(wt))]
        print(f"{acc} {meta['name']} L={len(wt)} npz_keys={keys} "
              f"mean_degree={np.mean([len(g) for g in graph]):.1f} "
              f"fixed={len(fixed)}")
        for temp in (0.3, 1.0):
            conds = {}
            for name, fn in [
                ("independent", lambda p: de.sample_independent(
                    p, wt, n_designs=args.n, temperature=temp,
                    fixed=fixed, seed=args.seed)),
                ("masked_refinement", lambda p: de.sample_masked_refinement(
                    p, wt, n_designs=args.n, temperature=temp, rounds=5,
                    remask_fraction=0.25, remask_strategy="mixed",
                    fixed=fixed, seed=args.seed, ca=ca,
                    neighbour_weight=1.5)),
            ]:
                for label, p in [(name, probs),
                                 (name + "_shuffled_probs", shuffled)]:
                    t0 = time.perf_counter()
                    designs = fn(p)
                    runtime = time.perf_counter() - t0
                    conds[label] = summarise(designs, wt, probs, graph,
                                             neigh, fixed, runtime)
            results[f"{acc}_T{temp}"] = conds
            print(f"  T={temp}")
            for label, s in conds.items():
                print(f"    {label:32s} logp={s['mean_logp']:+.3f} "
                      f"ident={s['identity_mean']:.3f}±{s['identity_sd']:.3f} "
                      f"[{s['identity_min']:.2f},{s['identity_max']:.2f}] "
                      f"pair_id={s['pairwise_identity']:.3f} "
                      f"compat={s['neighbour_compatibility']:+.3f} "
                      f"proxy={s['proxy']:.3f} "
                      f"fixed_ok={s['fixed_compliance']:.3f} "
                      f"{s['runtime_per_design_s']*1000:.0f}ms/design")

    # Aggregate across proteins per temperature/condition (mean of means).
    print("\nAGGREGATE (mean across 5 proteins)")
    agg = {}
    for temp in (0.3, 1.0):
        for label in results[f"{PROTEINS[0]}_T{temp}"]:
            rows = [results[f"{acc}_T{temp}"][label] for acc in PROTEINS]
            agg[f"T{temp}_{label}"] = {
                k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            a = agg[f"T{temp}_{label}"]
            print(f"  T={temp} {label:32s} logp={a['mean_logp']:+.3f} "
                  f"ident={a['identity_mean']:.3f}±{a['identity_sd']:.3f} "
                  f"pair_id={a['pairwise_identity']:.3f} "
                  f"compat={a['neighbour_compatibility']:+.3f} "
                  f"proxy={a['proxy']:.3f} fixed_ok={a['fixed_compliance']:.3f} "
                  f"{a['runtime_per_design_s']*1000:.0f}ms/design")
    print("\nJSON_AGGREGATE " + json.dumps(agg))


if __name__ == "__main__":
    main()
