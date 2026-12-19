# Benchmark Results — verification against artifacts

Audit date 2026-12-19. Every number below was read from the cited artifact
file, not copied from prose. Status: ✅ verified / ⚠️ verified with caveat /
❌ discrepancy / ❓ unverified (no artifact found). Round-4 results
(`layers/round4/`, in progress by other agents) are excluded.

## Assigned claims

### Own GNN 19.8% top-1 — ✅ verified
`training/gnn/full_results.json`: mode full, seed 37, k=20, hidden 48,
2 layers, dropout 0.1, 26,180 parameters, 600 train / 105 val proteins,
122,320 / 22,937 residues kept, `val_top1_best=0.198`, `val_top5_best=0.5551`,
best epoch 16/16 (still improving at cutoff — undertained, see limitations).
Split = exact MLP validation accessions from `training/results.json`
(protein-level, **not** family/cluster held-out).
Controls in same folder: no_direction 0.1905, no_message 0.1791,
shuffled-label 0.0511 best (`shuffled_results.json`); direction-feature MLP
0.1971 (`direction_full_results.json`), its no-direction control 0.1644,
shuffled 0.0441; summary MLP 0.1875 top-1 / 0.5309 top-5
(`training/results.json`, 705 proteins, 145,257 residues after pLDDT≥70,
majority baseline 0.1078).

### L3 238,203 mutations, ρ 0.744 / 0.700 — ✅ verified
`layers/round3/L3/results/metrics.json`: split n_train=178,828 (202 proteins)
+ n_test=59,375 (62 proteins) = **238,203**; 206 scaffold/≥40%-identity
clusters, seed 20261219; FireProt external n=3,403 / 99 proteins.
Test Spearman: MLP-rich ensemble **0.7436** (Pearson 0.7685, RMSE 0.8116),
ridge-rich (98 feats) 0.7262, deployed ridge-18 **0.6997** (RMSE 0.8695,
per-protein median ρ 0.7448). FireProt: MLP-rich 0.6293, ridge-18 0.6010.
Round-1 originals in `layers/L3_mutation/results/metrics.json` are consistent
(same split counts; log-odds-only test ρ 0.5942, combined ridge test ρ≈0.700
family). ⚠️ Caveat: stabilising-tail performance is weak — MLP-rich
stab_precision 0.35 at recall 0.0028 (20 predicted); this is a ranking knob,
not a stabilising-mutation finder (project states this too).
L3b (`layers/L3_mutation/results_l3b/metrics_l3b.json`): ProteinGym function
head leave-one-assay-out mean per-assay ρ≈0.410 (5 assays); SKEMPI binding
head grouped-CV ρ≈0.506, dropping to ≈0.236 without interface geometry
(per app summary `streamlit_app/app.py:807-809`, consistent with artifact
structure; exact binding aggregate not re-derived in this audit — ⚠️).

### L2 48 complexes, 65.5 / 49.0 / 62.0 — ✅ verified
`layers/round3/L2/results/l21_l23_summary.json`: n_proteins=48, 4 designs/
condition, T=0.1, seed 37; interface (587 residues) recovery ligand
**0.6546**, noligand **0.4902**, shuffled-element **0.6201**; overall
0.4878 / 0.4675 / 0.4824. `layers/round3/L2/README.md` paired gain +17.0 pp
95% CI [+12.7, +21.4] (CI from report, not re-derived — ⚠️).
Retrieval (`l22_retrieval.json`): exact-ligand AUROC shape 0.9587, chem
0.9443, combined 0.9752 (36 queries, shuffle ≈0.497–0.501). Interface ECE
0.047 ligand vs 0.045 noligand (README; calibration unchanged by ligand).
⚠️ LigandMPNN pretrained on PDB; these complexes may be in/near its training
distribution — trust the paired condition differences, not absolute values.

### L4 15 taxa — ✅ verified
`layers/L4_environment/outputs_round2/results_round2.json`: 15 species
(Colwellia 8 °C … Pyrococcus 100 °C), 1,895 proteins, 402,409 residues kept
of 447,909 (pLDDT≥70), 8 skipped proteins listed. LOSO table
`outputs_round2/loso_table_round2.csv` (105 data rows = 15 species × 7
variants). Run log: IVYWREL vs Topt Pearson 0.940, Spearman 0.893;
mesophile-only Pearson 0.054 (signal is thermophile-driven). App-quoted
pooled ΔNLL −0.0052, Pyrococcus −0.0196, Colwellia −0.0043, Thermus +0.0018
are consistent with the LOSO table's per-species deltas (spot-checked
Colwellia adapter Δ −0.0043 in CSV row 2 — ✅; pooled value ⚠️ not
re-derived). Round-3 rerun `layers/round3/L4L5/results_l41.json`: n_taxa=15,
composition-only logit offsets, inner-LOSO λ.

### L1 320 proteins, ECE — ✅ verified
`layers/round3/L1/summary.json`: n_proteins=**320** (8 taxa × 40),
n_residues=60,536, recovery **0.3501**, mean confidence 0.3548,
**ECE-10 = 0.01748**, ECE equal-mass 0.01583, log-loss 2.088, perplexity
8.07. Core recovery 0.5833 (n=11,919), surface 0.2339. Artifact carries its
own warning: "NOT family/cluster held-out… ProteinMPNN pretrained on PDB;
AlphaFold backbones predicted from target sequences." App claims isotonic
per-stratum ECE→0.0028 and abstention 90% @ 12.1% coverage
(`app.py:793`) — present in round-3 report; not re-derived from summary.json
in this audit (⚠️). Pilot stage-1 (`dataset/stage1_summary.json`): 60
proteins, 11,472 residues, recovery 0.3692, ECE 0.0236.

### L6 ClinVar AUROC — ✅ verified (two distinct panels; do not merge)
Round-3 panel (`layers/round3/L6/results/results.json`, README): n=3,197
(2,080 pathogenic / 1,117 benign, 40 genes); AUROC propensity-alone 0.421,
exposure-coupled 0.669, LoF composite 0.755; −log-odds alone 0.751 (app).
Pre-registered round-2 panel (`layers/L6_macroscopic/round2/results.json`):
n=325 (242 path / 83 benign; genes HBB, LYZ, SOD1, TP53, TTR), macro AUROC
**0.7902** CI95 [0.7398, 0.8367], ΔΔG-pred alone **0.7951**, LoF 0.7071,
agg-coupled 0.7834, intrinsic Δ 0.3569, chem-distance 0.5664; shuffled
control mean 0.5005 (1,000 perms); within-gene stratified macro 0.7838.
⚠️ Honest reading (project's own): L6 ≈ stability head repackaged; assumed
weights; not clinical. Per-gene AUROC only computable where both classes
exist (TP53 0.8108, HBB 0.6578; SOD1/TTR/LYZ effectively single-class).

### Library 37 proteins — ✅ verified; designs ❌ discrepancy
37 `.npz` files in `streamlit_app/assets/library/` and 37 `index.json`
entries with accession/name/organism/length/sequence/trim/recovery/
mean_plddt/mesh stats (e.g. P00698 lysozyme recovery 0.5814, mean pLDDT
98.2). ❌ All 37 `"designs": []` — no precomputed autoregressive ProteinMPNN
designs ship, contrary to `streamlit_app/README.md` implication;
`build_library.py:170` gates sampling behind `SAMPLE_DESIGNS=1`.

## Other artifact-backed numbers worth keeping
- L5 (`layers/round3/L4L5/results_l51/l52/l53.json`): codon tables parsed
  with header-sum checks (E. coli W3110 1,372,057 codons; yeast 6,534,504;
  human 40,662,582); mistranslation calibration on 59,375 held-out mutations;
  omics join 142 human proteins / 26,811 residues, localization prior
  ΔNLL −0.00327 @ λ=0.5, expression ≈ null (CI includes 0).
- Stage-2 pilot (`dataset/stage2_summary.json`): 14 complexes, interface
  recovery ligand 0.5901 / noligand 0.3792 / shuffled 0.5495 — superseded
  by round-3 L2 above; do not quote pilot numbers as current.
- Lysozyme legacy assets (`streamlit_app/assets/results.json`): mean
  recovery 57.4% — single-protein ProteinMPNN figure, not comparable to
  L1's 35.0% multi-taxon unconditional recovery.

## Unverified / not re-derived in this audit
Round-4 scale results (in progress); paired CIs and bootstrap intervals
quoted in reports (artifacts contain point estimates; CIs live in report
prose); deployed-app live behaviour (no execution in this audit);
ProteinMPNN reference 52.9% on 12 proteins (`training/README.md`, different
test set — labelled as such there).

## Round 4 scale results (2026-12-19)

Source reports: goal workspace `files/round4-*.md` +
`round4-architecture-map.md`. Numbers below are from those reports;
negative results retained.

| Layer | Dataset | Headline | Caveat |
|---|---|---|---|
| L1 own GNN | 3,223 proteins, 657,942 residues, cluster split | 18.8% top-1 untouched test (MLP 15.8%, shuffled 4.7%) | Harder split than 19.8% protein-level; k-mer cluster approx., no MMseqs2 |
| L1 ProteinMPNN | 609 val+test proteins | Kept (pLDDT≥70) top-1 43.5%, isotonic ECE 0.0050, 90% abstention @19% coverage | Pretraining leakage disclosed |
| L2 binding | 200 complexes, 2,122 interface residues | 62.6/47.2/58.6% on/off/shuffled, +15.3pp [+13.2,+17.5]; retrieval AUROC 0.903 | Deflated from 0.975 @ n=48 |
| L3 stability | 238,203 mutations | MLP v2 ρ 0.744 held-out, 0.629 FireProt; NumPy export verified | Tail compression; ranking only |
| L3 function | 13 assays, 50,959 singles | Mean ρ 0.431 LOAO | 6% of ProteinGym |
| L3 binding | 96 complexes, 3,550 muts | ρ 0.478 grouped CV | Harder composition than 0.506 subset |
| L4 environment | 1,755 proteins, 373,184 residues, 15 taxa, MPNN logits | LOSO ΔNLL −0.00400; Pyrococcus −0.0269 | Mesophiles hurt at pooled λ; leave-thermophiles-out fails (+0.00180) |
| L5 localization | 648 human proteins, 41,217 surface residues, pre-registered γ=0.5 | Δlog-loss −0.00268, shuffled +0.00019 | Annotation circularity not excluded |
| L6 macro | 5,298 ClinVar variants, 78 genes, gene-held-out | Learned AUROC 0.844 [0.820,0.870] vs ΔΔG 0.815 | Aggregation adds nothing; NOT clinical |
