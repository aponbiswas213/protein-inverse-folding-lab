# Reproducibility

Snapshot 2026-12-19. Goal: a fresh machine can rebuild every artifact and
re-derive every number in `BENCHMARK_RESULTS.md`. Current state: mostly
possible from READMEs + cached data, with the gaps listed at the end.

## Environment
- Python 3.12.3 venv at `.venv/` (pyvenv.cfg recorded). CPU-only VM
  (~4 cores / ~7 GB per `training/README.md`); all training CPU PyTorch.
- App deps: `streamlit_app/requirements.txt` (streamlit≥1.37, plotly≥5.22,
  numpy, pandas, scipy, scikit-image) — **unpinned above lower bounds**;
  research venv additionally has torch (version not recorded in repo).
- No lockfile, no Dockerfile, no CI. Pin before Phase 7 release.

## Seeds (recorded in artifacts)
Own models 37; L2 37 (T=0.1, 4 designs/condition); L3/L3b/L6 20261219;
L4 round-2 seed 0, round-3 L4.1 seed 20261219; design sampler default 37
(user-settable in app). Single-seed training throughout — reruns reproduce
point values, not variance.

## Rebuild paths (per component)
| Artifact | Command (from component README) | Inputs |
|---|---|---|
| Library assets | `../.venv/bin/python build_library.py` in `streamlit_app/` (`SAMPLE_DESIGNS=1` for designs) | AlphaFold API + ProteinMPNN subprocess; cache `/tmp/protein_library_cache` |
| Own MLP | `training/download_data.py --per-taxon 300` then `training/train_model.py --epochs 60` | UniProt + AlphaFold, resumable cache `training/data/` |
| Own GNN | `training/gnn/train_gnn.py --mode full --epochs 16` (builds `/tmp/gnn_graph_cache_k20.npz` first run) | `training/data/`, split from `training/results.json` |
| Direction MLP | `training/gnn/train_direction_mlp.py --modes full,no_direction,shuffled` | Needs GNN graph cache (run GNN once first) |
| L3 ΔΔG | `layers/L3_mutation/run_l3.py`, then `run_l3b.py` | Zenodo zips in `data_raw*/`, MPNN cache `results/mpnn_cache/` |
| L3 round-3 | `layers/round3/L3/run_round3_l3.py` + `supplement_val_pw21.py` | Read-only reuse of round-1 data |
| L1 round-3 | `layers/round3/L1/collect.py` then `analyze.py` | UniProt/AlphaFold/ProteinMPNN, resumable cache |
| L2 round-3 | `layers/round3/L2/scripts/{prep,run_mpnn_parallel,analyze,retrieval}.py` | RCSB PDBs cached in `pdbs/`, LigandMPNN |
| L4 | `layers/L4_environment/{download_round2,run_l4_round2,make_figure_round2}.py` | UniProt/AlphaFold, cache `data_round2/` |
| L6 round-3 | `layers/round3/L6/run_l6_round3.py` | ClinVar ~460 MB cached in `data/` |
| Connectors | `cd platform && python -m connectors.make_schemas && python -m connectors.tests.test_connectors` | — |
| App | `cd streamlit_app && pip install -r requirements.txt && streamlit run app.py` | Shipped assets; live UniProt/AF APIs |

## Determinism & caching notes
Collectors are resumable and skip cached downloads; several caches live in
`/tmp` (library build, GNN graph) and must be rebuilt on a fresh machine.
AlphaFold/UniProt live fetches are unpinned (`pred[0]`, current DB version)
— library/training assets are frozen snapshots, live-path results may drift
as upstream DBs update. L3 source zips carry md5s in metrics JSON; ClinVar
file mtime recorded in L6 run log. Weights inventory with hashes:
`gnn_weights.npz` md5 a08d69d0…, `stability_head.json` md5 cd8715b7…
(identical in `layers/L3_mutation/` and `streamlit_app/assets/`),
`training/gnn/full_model.pt` md5 ee4d1cf9….

## Gaps to close (Phase 1/7)
1. Lockfile + torch version; container or environment.yml.
2. Data manifest: every raw download with URL, version, date, hash,
   licence (see DATA_SOURCES.md "not recorded" rows).
3. Move `/tmp` caches under repo `cache/` (gitignored) with rebuild docs.
4. Multi-seed runs for own models; record hardware + wall time (GNN full
   run: 129.9 s recorded in results JSON — good practice, keep it).
5. CI: connector tests + parser/golden tests (TEST_REPORT.md) + docs-number
   diff against artifacts.
6. Versioned releases tagging code+assets+docs together; CHANGELOG entries
   per release.
