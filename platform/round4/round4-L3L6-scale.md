# Round 4 — L3/L6 scale-up: exported MLP stability head, 13-assay function head, 96-complex binding head, learned L6 mixing weights on held-out genes

**One-sentence result:** the MLP stability head v2 is now exported and
verified (test ρ 0.744, FireProt 0.629, NumPy≡PyTorch to 7×10⁻⁷); the
function head grew 5→13 assays / 11,013→50,959 singles and improved on the
original five assays (mean per-assay ρ 0.410→0.428, 0.451 with the MLP ΔΔG
feature); binding grew 37→96 complexes / 2,540→3,550 mutations (ρ 0.478 on
the harder expanded mix, exact 0.506 replication on the old subset); and L6
learned mixing weights trained on 39 genes beat every untrained score on
39 held-out genes (AUROC 0.844 vs LoF composite 0.774 and ΔΔG-alone 0.815)
on a 5,298-variant/78-gene ClinVar panel — but aggregation propensity itself
still adds nothing once ΔΔG/exposure are present, and none of this is
clinical or "all proteins".

Code/data: `~/workspace/protein-inverse-folding-lab/layers/round4/L3L6/`
(`PREREGISTRATION.md` fixed before scoring, `common.py`, `step1..4*.py`,
`export/`, `results/`, `L3_MEGA.md`, `L6_MEGA.md`); connectors in
`layers/round4/connectors/`. `streamlit_app` was not touched. CPU-only.

## Is it large data now? (per sublayer, with numbers)
| Sublayer | Before | Now | Verdict |
|---|---|---|---|
| Stability MLP | 178,828 train muts, weights unsaved | same data, **exported+verified** | Large for a head; export was the gap, now closed |
| Function | 5 assays / 11,013 singles | **13 assays / 50,959 singles** (ProteinGym total 217 assays/696k singles → 6–7% coverage) | 4.6× larger, still a small slice of ProteinGym |
| Binding | 37 complexes / 2,540 muts | **96 complexes / 3,550 muts** (84.7% of SKEMPI unique singles) | Most of SKEMPI singles; complexes still filtered ≥10 |
| L6 panel | 3,197 variants / 40 genes (assumed weights, same-panel) | **5,298 / 78 genes, learned weights, gene-held-out** (2.7% of eligible ClinVar variants) | 1.7× panel + honest split; coverage still capped by design |

## 1. MLP stability head v2 export
Round 3 saved no weights, so the identical protocol was retrained (same
cached rich dataset, same cluster split train 178,828/test 59,375, 98
features, 98→64→32→1 GELU, seeds 10/11/12, 14 epochs). It reproduced
Round 3 exactly: **test ρ 0.7436, Pearson 0.768, RMSE 0.812; FireProt
ρ 0.629, RMSE 1.457**; per-seed ρ 0.742/0.742/0.743.
Export in `layers/round4/L3L6/export/`: `stability_mlp_v2.npz` (W1/b1/W2/b2/
W3/b3 for 3 seeds + feature mean/sd), `stability_mlp_v2.json` (feature
order/definitions for all 98, chemistry tables incl. BLOSUM62, architecture,
inference formula, metrics, caveats), `stability_mlp_v2_inference.py`
(pure-NumPy, exact-erf GELU, includes 98-feature builder).
Verification: NumPy vs PyTorch max |Δ| **6.9×10⁻⁷** on all 59,375 test
vectors (4.6×10⁻⁷ FireProt); copied feature builder vs Round 3 original
max diff **0.0**; standalone module end-to-end on lysozyme
I74T ΔΔG +3.38, D85H +1.77, T88N +1.37 kcal/mol, identical to pipeline.
**Inputs needed per position:** wt/mut letters, chain sequence + CA
coordinates (burial 8/10/12 Å, neighbour composition, centroid, windows),
and ProteinMPNN v_48_020 unconditional log_p[20] for the chain backbone
alone. Sequence alone is not enough. Sign: ΔΔG<0 stabilising.

## 2. Function head: 5 → 13 assays
Predeclared candidates (metadata only; Expression/Stability/membrane/
Tsuboyama excluded), AlphaFold structures for the 8 new assays (disclosed
difference from original 5 experimental PDBs), acceptance ≥800 kept and
≥60% singles — first 8 all passed with ≥99.7% kept. LOAO, within-assay
z-scores, per-assay Spearman only, raw scores never pooled.
Total **50,959 singles** (was 11,013). Per-assay ρ (all-18): BLAT .689,
CALM1 .162, SUMO1 .379, GFP .487, DLG4 .423, PTEN .468, P53 .467,
UBC9 .376, TPK1 .244, RASH .429, DYR .352, AMIE .565, CBS .282.
Means of per-assay ρ: all-13 all18 **0.410**, chem+burial+MLP-ΔΔG **0.431**;
original-5 under expanded training **0.428** (Δ +0.018 vs previous 0.410 —
the like-for-like gain from more training assays), 0.451 with MLP-ΔΔG;
new-8 mean 0.398/0.419. Zero-shot −MLP-ΔΔG 0.386 > −ridge-ΔΔG 0.360 >
log-odds 0.289 (13-assay means): the better stability head is a better
function prior, and most DMS signal here remains stability in disguise.
Controls: shuffled labels mean ρ ≈ −0.01…0.02 with prediction SD ~0.02 vs
0.38 real; permuted features ρ ≈ 0.001. CALM1 remains the failure case.

## 3. Binding head: 37 → 96 complexes
Same filters, threshold ≥30→≥10 unique singles/complex: **3,550 mutations,
96 complexes, 94 protein pairs**, 0 unmapped. Grouped 5-fold by protein
pair: all+interface **ρ 0.478 [0.412,0.536], RMSE 1.39**, per-complex
median 0.384. The ≥30 subset inside the same run replicates Stage 3b
exactly (2,540/37, ρ 0.506), so the drop is composition (smaller, harder
complexes), not regression. Ablations unchanged in character: no-interface
0.237, chemistry-only 0.241, log-odds zero-shot −0.033, MLP-ΔΔG feature
0.480 ≈ ridge-ΔΔG 0.479. Controls clean (shuffled ρ −0.05…0.03, pred SD
~0.14 vs 0.87; permuted −0.024). Partner context is still interface
geometry only — partner-backbone MPNN remains the main untested lever.

## 4. L6: learned mixing weights, held-out genes, larger panel
Panel criteria = Round 3 exactly except 80 genes accepted (209 tried):
**5,298 variants (3,540 path / 1,758 benign), 78 genes** with variants.
Whole-panel untrained AUROCs replicate Round 3: L6.1 0.428, L6.2 0.671,
L6.3 0.747, ΔΔG_MLP 0.781, −log-odds 0.728.
Primary gene split (39 train genes/2,287 variants → 39 test genes/3,011),
logistic ridge, λ by gene-grouped CV in train genes:
L6.1 **0.429** [0.395,0.461] → L6.2 **0.691** → L6.3 **0.774** [0.749,0.802]
→ F learned mixing [L62,L63] 0.779 (Δ vs L6.3 +0.005 [−0.001,0.010], n.s.)
→ ΔΔG-alone 0.815 → **G learned full 0.844 [0.820,0.870]**
(Δ vs L6.3 +0.070 [0.049,0.090]; Δ vs ΔΔG-alone +0.029 [0.016,0.043]);
I learned without aggregation 0.846; H learned without MPNN/ΔΔG 0.804.
Per-gene median and within-gene stratified AUROC tell the same story
(G 0.893/0.874, I 0.896/0.878, ΔΔG 0.862/0.841, L6.3 0.784/0.795).
5 repeated gene splits: G 0.814±0.015, I 0.815±0.015, ΔΔG 0.785±0.018,
L6.3 0.739±0.015 — learned weights generalise across genes, primary split
was somewhat easy. Learned G weights: ΔΔG +0.83, L62 +0.38, chem +0.35,
burial +0.28, **L61 −0.36**: propensity enters negatively; dropping
aggregation entirely (I) matches G. The macroscopic layer's value is
learned combination of stability/exposure/chemistry, not amyloid propensity
on a general ClinVar panel. **Not clinical.**
Controls: global label shuffle mean AUROC 0.491 (SD 0.124, max 0.799 <
0.844); within-gene shuffle mean 0.726 is *not* a clean null for learned
models (preserves per-gene pathogenic fraction, which feature means
predict) — reported as composition effect. I56T sign flip intact
(L6.1 −0.076 → L6.2 +0.137).

## 5. Design/creation link (candidates, not validated)
Lysozyme saturation: 2,470 single mutants scored by MLP head; top
stabilising candidates (precursor numbering) N62V −0.49, A114L −0.47,
N62I −0.47, A126W −0.44, N62C −0.42 kcal/mol; **none** predicted <−0.5
(tail compression — shortlist ranking only; Round 3 tail-specialist
P@500 was 0.42). Amyloid controls rank near the destabilising end
(I74T rank 2392/2470). 21 candidate sequences sampled from the MPNN
unconditional distribution + greedy argmax, scored by summed
single-mutant ΔΔG (crude, no epistasis; unconditional sampling is not
autoregressive ProteinMPNN design). All candidates require experimental
testing; nothing here is synthesis-ready.

## 6. Mega files + connectors
`L3_MEGA.md` / `L6_MEGA.md` in the round4 dir: heads, exports, manifests,
coverage vs source totals (ProteinGym 13/217 assays; SKEMPI 84.7% of
unique singles; ClinVar panel 2.7% of eligible variants — "all proteins"
is not achieved and the caps are stated). Connectors:
`layers/round4/connectors/connector_L3_mutation.md`,
`connector_L6_macro.md`, `connector_L3_to_L6.md` + JSON schemas
(`l3_mutation_record.schema.json`, `l6_macro_record.schema.json`):
18/98 feature definitions, units, ΔΔG sign conventions (stability <0
stabilising vs binding >0 weaker — never merge), log-odds/burial/RSA
definitions, panel criteria, leakage rules, not-clinical label, versioning.

## Limitations
Single mutants/no epistasis everywhere; AlphaFold structures for new DMS
assays and L6 panel; MPNN pretraining leakage disclosed; DMS assays still
6% of ProteinGym and biased to soluble proteins; binding partner backbone
not shown to MPNN; ClinVar labels are assertions with circularity and
mixed mechanisms; learned L6 weights fit ClinVar agreement; design
candidates unvalidated. Expression head still absent.

## Explain-back questions for Apon
1. Binding ρ fell 0.506→0.478 when we added 59 complexes, yet we call the
   expansion a success and the old number replicated exactly. Why is the
   lower number on more data more trustworthy, and what would you check
   before claiming a model got worse?
2. Learned L6 model G (0.844) beats ΔΔG-alone (0.815), but model I with
   *no aggregation features at all* matches G (0.846) and L6.1's learned
   weight is negative. What does that say about what the macroscopic layer
   is actually doing on a general disease panel, and on what panel would
   aggregation propensity deserve a positive weight?
3. Shuffling labels within train genes gave AUROC 0.726 for the learned
   model, while global shuffling gave 0.491. Explain what information the
   within-gene shuffle preserves, why a learned model can exploit it even
   on held-out genes, and why pooled AUROC needs per-gene companions.

## Reproduce
```bash
cd ~/workspace/protein-inverse-folding-lab/layers/round4/L3L6
OMP_NUM_THREADS=2 ../../../.venv/bin/python step1_export_mlp.py
OMP_NUM_THREADS=2 ../../../.venv/bin/python step2_function_binding.py
OMP_NUM_THREADS=2 ../../../.venv/bin/python step3_l6.py
OMP_NUM_THREADS=2 ../../../.venv/bin/python step4_design.py
```
Resumable caches in `cache/`; panel/predictions in `results/`.
Sources/licences: Tsuboyama CC BY 4.0; ProteinGym MIT (cite original DMS
authors per assay); SKEMPI 2.0 paper CC BY 4.0, no explicit data licence
(do not redistribute raw); ClinVar NCBI; UniProt/AlphaFold CC BY 4.0;
RCSB PDB; ProteinMPNN (Dauparas et al., Science 2022).
