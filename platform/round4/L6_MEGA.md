# L6 MEGA — macroscopic layer (aggregation × exposure + LoF), Round 4
**NOT clinical, NOT evidence about any real patient variant.**
Connector: `../connectors/connector_L6_macro.md`, `../connectors/connector_L3_to_L6.md`.
Report: `~/workspace/goals/context-aware-protein-inverse-folding-megaproject/files/round4-L3L6-scale.md`

## Panel manifest + coverage (honest)
ClinVar variant_summary (NCBI, Round 3 download reused read-only;
pre-registered criteria in `PREREGISTRATION.md`): 194,553 eligible
missense variants / 15,254 genes → ranked genes, UniProt≡AlphaFold,
length 50–1000, WT-match, pLDDT≥50, cap 80/class/gene →
**panel 5,298 variants (3,540 pathogenic / 1,758 benign), 78 genes**
(80 accepted; RUNX1/WT1 contributed 0, isoform numbering).
Coverage: **2.7% of eligible variants, 0.5% of eligible genes** — the cap,
length limit and structure requirement are the binding constraints, not
compute. Not "all proteins". Sources: ClinVar (NCBI, cite Landrum et al.),
UniProtKB reviewed human (CC BY 4.0), AlphaFold DB (CC BY 4.0),
ProteinMPNN v_48_020, L3 heads (see L3_MEGA.md).
Artifacts: `results/l6_panel_scored.csv.gz`, `results/l6_panel_meta.json`,
`results/step3_l6.json`, `results/step3_l6_within_gene_supplement.json`.

## Scores
L6.1 aggregation Δ alone; L6.2 exposure-coupled; L6.3 LoF composite
(assumed weights, Round 3 formulas unchanged); learned logistic models
F [L62,L63], G full [L61,L62,chem,burial,−logodds,special,ΔΔG_MLP],
H no-MPNN/ΔΔG, I no-aggregation. Learned weights train on train genes
only (primary split 39/39 genes, seed 20261219; λ by gene-grouped CV).

## Results (held-out test genes, primary split: 3,011 variants)
| Score | AUROC [gene-cluster 95% CI] | per-gene median | within-gene stratified |
|---|---|---|---|
| L6.1 aggregation alone | 0.429 [0.395,0.461] | 0.429 | 0.408 |
| L6.2 +exposure | 0.691 [0.660,0.727] | 0.707 | 0.705 |
| L6.3 LoF composite (assumed) | 0.774 [0.749,0.802] | 0.784 | 0.795 |
| F learned mixing [L62,L63] | 0.779 [0.752,0.807] | 0.791 | 0.800 |
| ΔΔG_MLP alone (L3) | 0.815 [0.785,0.847] | 0.862 | 0.841 |
| −log-odds alone | 0.757 | 0.789 | 0.776 |
| H learned, no MPNN/ΔΔG | 0.804 | 0.854 | 0.840 |
| **G learned full** | **0.844 [0.820,0.870]** | 0.893 | 0.874 |
| I learned, no aggregation | 0.846 [0.822,0.873] | 0.896 | 0.878 |

Δ G−L6.3 = +0.070 [0.049,0.090]; Δ G−ΔΔG-alone = +0.029 [0.016,0.043].
5 repeated gene splits: G mean 0.814±0.015, I 0.815±0.015, ΔΔG 0.785±0.018,
L6.3 0.739±0.015. Whole-panel untrained (5,298): L6.1 0.428, L6.2 0.671,
L6.3 0.747, ΔΔG_MLP 0.781 — Round 3 pattern replicates at 1.7× panel size.
Learned G weights (standardised): ΔΔG_MLP +0.83, L62 +0.38, chem +0.35,
burial +0.28, special +0.14, −logodds +0.01, **L61 −0.36** (aggregation
propensity enters negatively once exposure/ΔΔG present; I without any
aggregation term matches G — aggregation adds no ranking value here).

## Controls (read carefully)
- Global label shuffle (20×): G test AUROC mean 0.491, SD 0.124, max 0.799
  < real 0.844. Wide spread = correlated-feature random-direction trap.
- Within-gene label shuffle (20×): mean 0.726 — **not** a clean null for a
  learned model: it preserves per-gene pathogenic fraction, and feature
  means (burial/ΔΔG) predict that fraction across genes. Reported as a
  composition-effect measurement, not as leakage evidence either way.
- I56T mechanism: L6.1 −0.076 → L6.2 +0.137 (Round 3, unchanged formulas);
  ΔΔG_MLP I74T +3.38 kcal/mol.

## Reproduce
```bash
cd ~/workspace/protein-inverse-folding-lab/layers/round4/L3L6
OMP_NUM_THREADS=2 ../../../.venv/bin/python step3_l6.py  # panel cached in results/
```
Limitations: ClinVar assertion bias/circularity; mechanisms mixed in one
label; monomer AlphaFold burial; pLDDT<50 excluded; indels/GoF/expression
out of domain; learned weights fit ClinVar agreement, not biology truth.
