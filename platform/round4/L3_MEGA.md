# L3 MEGA — mutation heads (stability / function / binding), Round 4
Research only, NOT clinical. Connector: `../connectors/connector_L3_mutation.md`.
Report: `~/workspace/goals/context-aware-protein-inverse-folding-megaproject/files/round4-L3L6-scale.md`

## Heads and exports
| Head | Artifact | Train n | Held-out headline |
|---|---|---|---|
| Stability MLP v2 (98 feat, 3-seed ens) | `export/stability_mlp_v2.npz` + `.json` + `stability_mlp_v2_inference.py` (pure NumPy) | 178,828 muts / 202 proteins | test ρ **0.744** (59,375 muts/62 prot), FireProt ρ **0.629** (3,403) |
| Stability ridge-18 (Stage 3) | `../../L3_mutation/stability_head.json` | same | ρ 0.700 / 0.601 |
| Function ridge (18 feat / +MLP-ΔΔG) | `results/step2_function_binding.json`, `results/function_loao_predictions.csv` | LOAO, 13 assays | mean per-assay ρ 0.410 (all18) / **0.431** (chem+burial+MLP-ΔΔG) |
| Binding ridge+interface | same JSON, `results/binding_oof_predictions.csv` | grouped-pair CV, 96 complexes | OOF ρ **0.478** (3,550 muts); ≥30 subset replication ρ 0.506 |

Signs: stability ΔΔG<0 stabilising; binding ΔΔG>0 weaker; DMS z>0 fitter,
never pooled. Inputs per position: wt/mut, sequence, CA coords,
ProteinMPNN v_48_020 unconditional log_p[20] (chain alone); binding adds
partner CA. Export verification: NumPy vs PyTorch max |Δ| 6.9e-07 on all
59,375 test vectors; feature builder identical to Round 3 (max diff 0.0);
standalone inference verified end-to-end on lysozyme I74T/D85H/T88N.

## Dataset manifest + coverage vs source totals (honest)
| Source | Used here | Source total | Coverage |
|---|---|---|---|
| Tsuboyama stability (Zenodo 7992926, CC BY 4.0) | 238,203 muts / 264 proteins (178,828 train) | processed Fig3 set as distributed | all rows passing Round-1 filters |
| FireProtDB (external) | 3,403 muts / 99 proteins | best-pH subset as distributed | evaluation only, never trained |
| ProteinGym v1.3 DMS (MIT; underlying data cite originals) | **13 assays, 50,959 singles** | 217 assays, 696,311 singles (64 are Tsuboyama, excluded as L3 labels) | **6.0% of assays, 7.3% of singles** — not "all proteins" |
| SKEMPI 2.0 (paper CC BY 4.0; no explicit data licence — do not redistribute raw) | **3,550 muts / 96 complexes / 94 pairs** | 4,193 unique singles with affinities; 348 complex entries | **84.7% of unique singles**, 27.6% of complex entries (≥10 singles/complex filter) |

Function assays: original 5 experimental PDBs (BLAT 1BTL, CALM1 1CLL,
SUMO1 1A5R, GFP 1EMA, DLG4 1BE9) + 8 new AlphaFold structures
(PTEN P60484, P53 P04637, UBC9 P63279, TPK1 Q9H3S4, RASH P01112,
DYR P0ABQ4, AMIE P11436, CBS P35520), predeclared order/acceptance in
`PREREGISTRATION.md`. Per-assay ρ (all18): BLAT .689, CALM1 .162,
SUMO1 .379, GFP .487, DLG4 .423, PTEN .468, P53 .467, UBC9 .376,
TPK1 .244, RASH .429, DYR .352, AMIE .565, CBS .282.
Original-5 mean under expanded training: 0.410 → **0.428** (all18),
0.451 with MLP-ΔΔG feature. Zero-shot −MLP-ΔΔG mean ρ 0.386 (13 assays)
vs −ridge-ΔΔG 0.360 vs log-odds 0.289.

Binding: interface geometry remains the signal (no-interface ρ 0.237 →
0.478); chain-alone log-odds ρ −0.033; MLP-ΔΔG feature 0.480 vs ridge-ΔΔG
0.479. Expanded set is harder (smaller complexes): ρ 0.478 < 0.506 on the
≥30 subset — composition change, not regression (subset replicates exactly).

## Design link
`results/step4_design.json` + `design_lysozyme_saturation.csv`: 2,470
lysozyme single mutants scored; top stabilising candidates N62V (−0.49),
A114L, N62I, A126W, N62C (precursor numbering); **zero** predicted
ΔΔG<−0.5 (tail compression). 21 candidate sequences from MPNN
unconditional distribution scored by summed single-mutant ΔΔG (crude, no
epistasis). Candidates only, NOT validated/synthesis-ready.

## Reproduce
```bash
cd ~/workspace/protein-inverse-folding-lab/layers/round4/L3L6
OMP_NUM_THREADS=2 ../../../.venv/bin/python step1_export_mlp.py
OMP_NUM_THREADS=2 ../../../.venv/bin/python step2_function_binding.py  # resumable caches in cache/
OMP_NUM_THREADS=2 ../../../.venv/bin/python step4_design.py
```
Limitations: single mutants/no epistasis; AlphaFold structures for new
assays; MPNN pretraining leakage disclosed; CALM1-type signalling proteins
poorly predicted; binding partner context = geometry only (no partner
backbone in MPNN); expression head still absent.
