# Protein Intelligence & Inverse Folding Lab — Phase 0 Audit

Audit date: 2026-12-19. Scope inspected (read-only): `streamlit_app/`,
`platform/`, `layers/` (excluding in-progress `layers/round4/`, owned by other
agents and **not** audited here), `training/`, `dataset/`, and reports in
`~/workspace/goals/context-aware-protein-inverse-folding-megaproject/files/`.
Method: code reading + artifact inspection (JSON/CSV/logs/weights inventory).
No project code was executed for this audit; see `TEST_REPORT.md`.
All paths below are relative to `~/workspace/protein-inverse-folding-lab/`
unless stated. Companion docs: `BENCHMARK_RESULTS.md` (number verification),
`KNOWN_LIMITATIONS.md` (bugs), `DEVELOPMENT_ROADMAP.md` (phases 0–7).

## Verdict in one paragraph

This is a real, unusually honest research platform, not a demo shell: seven
layers (L1 shape→sequence calibration, L2 binding context, L3 mutation
ΔΔG/function/binding, L4 environment, L5 mRNA/omics/mistranslation, L6
macroscopic/ClinVar, L7 integrated Streamlit instrument) each with measured
results, baselines, shuffled/ablation controls, and trained/prototype/null
labels kept visible in-app (`streamlit_app/app.py:789-845`). Every headline
number assigned for verification was traced to an artifact and matched
(see table). The serious problems are at the **seams**: (1) the deployed ΔΔG
head is fed own-GNN log-odds on live/upload paths although it was trained on
ProteinMPNN log-odds, so its quoted ρ=0.700 does not apply there; (2) the PDB
parser silently mangles several real-world structure classes (HETATM,
altlocs, multi-model, missing atoms, multi-chain context); (3) B-factor and
pLDDT are conflated under one ambiguous label; (4) design sampling is
independent per position (disclosed in-app, but still the weakest link in the
"create new proteins" claim, and precomputed autoregressive designs are
currently absent — all 37 library `designs` arrays are empty). Scientific
limits are mostly already stated by the project itself; the audit confirms
them rather than discovering hidden overclaiming, with the ΔΔG seam the main
exception.

## Headline-number verification (summary; full table in BENCHMARK_RESULTS.md)

| Claim | Status | Artifact + value found |
|---|---|---|
| Own GNN 19.8% top-1 | ✅ verified | `training/gnn/full_results.json`: `val_top1_best=0.198`, top-5 0.5551, 600 train/105 val proteins, 26,180 params |
| L3 238,203 mutations, ρ 0.744 / 0.700 | ✅ verified | `layers/round3/L3/results/metrics.json`: n_train 178,828 + n_test 59,375 = 238,203; MLP-rich test Spearman 0.7436; ridge-18 test 0.6997 |
| L2 48 complexes, 65.5 / 49.0 / 62.0% | ✅ verified | `layers/round3/L2/results/l21_l23_summary.json`: n_proteins 48, interface recovery ligand 0.6546 / noligand 0.4902 / shuffled 0.6201 (587 interface residues) |
| L4 15 taxa | ✅ verified | `layers/L4_environment/outputs_round2/results_round2.json`: 15 species in `proteins_per_species`, 1,895 proteins, 402,409 residues kept; also `layers/round3/L4L5/results_l41.json` `n_taxa=15` |
| L1 320 proteins, ECE | ✅ verified | `layers/round3/L1/summary.json`: n_proteins 320, n_residues 60,536, recovery 0.3501, ECE-10 0.01748 |
| L6 ClinVar AUROC | ✅ verified (two panels) | `layers/round3/L6/results/results.json` + README: n=3,197, AUROC 0.421/0.669/0.755; `layers/L6_macroscopic/round2/results.json`: n=325, macro 0.7902, ΔΔG-alone 0.7951 |
| Library 37 proteins | ✅ verified | 37 `.npz` in `streamlit_app/assets/library/` + 37 entries in `index.json` |

No fabricated numbers were found. Two labelling discrepancies (not numeric
errors): the app/README imply precomputed ProteinMPNN designs exist for the
library, but `index.json` has `"designs": []` for all 37 (sampling is gated
behind `SAMPLE_DESIGNS=1` in `streamlit_app/build_library.py:170` and was
apparently never run for the shipped assets); and the mutation-explorer
caption quotes ρ=0.700 unconditionally although that value was measured with
ProteinMPNN log-odds input (bug B1, `KNOWN_LIMITATIONS.md`).

## Architecture audit

- **App** (`streamlit_app/app.py`, 861 lines; `protein_core.py`, 257 lines):
  three input pathways — curated library (precomputed ProteinMPNN
  unconditional probs + meshes), live UniProt search → AlphaFold DB fetch,
  PDB upload (chain selector, residue-range trim, 1,500-residue cap).
  Live/upload inference is the project's own GNN exported to NumPy
  (`assets/gnn_weights.npz`, md5 `a08d69d0…`), so no PyTorch at runtime;
  `requirements.txt` is streamlit/plotly/numpy/pandas/scipy/scikit-image
  (unpinned except lower bounds — reproducibility risk, see REPRODUCIBILITY).
- **3D viz**: Plotly `Mesh3d` molecular surface (SDF + marching cubes,
  `protein_core.surface_mesh`, spacing 0.65–1.15 Å by size, sphere-union
  fallback), residue network (<10 Å edges), and dissect/explode view with
  backbone/neighbour/disulfide strings and surface ghost
  (`app.py:298-487`). Genuine 3D geometry from atoms, not a render trick.
  Colour thresholds for burial differ between surface mesh (≥21/≥15 in
  `protein_core.py` COLORS logic) and app metrics (core ≥18, surface <12) —
  cosmetic inconsistency, bug B7.
- **Connectors** (`platform/connectors/`, schema v1.0.0): 9 message types,
  dataclasses + JSON Schemas + examples + leakage ban-list validators
  (coding DNA/mRNA, native codons, neighbour identities rejected). This is
  the only tested component. **But the app does not use the connectors** —
  layers communicate via files/JSON assets, so "integration" is contractual,
  not runtime. Round-4 connector drafts exist under `layers/round4/connectors/`
  (not audited).
- **Vendored models**: `ProteinMPNN/` (MIT, ©2022 Dauparas; vanilla/soluble/CA
  weights v_48_002/010/020/030) and `LigandMPNN/` (MIT, ©2024; ligand
  v_32_020_25 + protein v_48_020). Used offline for library probs, L2, L3
  features. No project LICENSE file at repo root was found — the project's
  own code licence is unstated (gap for Phase 7).
- **Own models**: geometric MLP (25 features, 18.8%), direction-feature MLP
  (19.7%), message-passing GNN (19.8%) in `training/`; L3 ridge-18 ΔΔG head
  exported as plain JSON (`streamlit_app/assets/stability_head.json`,
  byte-identical to `layers/L3_mutation/stability_head.json`, md5
  `cd8715b7…`); round-3 MLP-rich ΔΔG (ρ=0.744) is **not** the deployed head.
- **Repo hygiene**: no `.git` at lab root (only inside vendored ProteinMPNN);
  ~3.8 GB in `layers/` (raw zips, caches, ClinVar ~460 MB), 180 MB
  ProteinMPNN, 133 MB training. Large derived caches are rebuildable but not
  separated from source; no CI, no lockfile, one test file total.

## Data, evaluation, leakage (summary; details in DATA_SOURCES.md / SCIENTIFIC_METHODOLOGY.md)

Strengths: protein/cluster-level splits where it matters most (L3 scaffold/
≥40%-identity clusters, seed 20261219; L4 leave-one-species-out with inner
λ selection; L3b leave-one-assay-out / grouped CV; L6 pre-registration before
scoring, twice); shuffled-label and permuted-feature controls throughout;
sign-convention flip between Tsuboyama and FireProt caught and unit-checked;
coding-sequence leakage explicitly banned and quantified in L5.
Weaknesses: own-model and L1 splits are protein-level, **not family/cluster
held-out** (homologues can straddle; both READMEs admit this); AlphaFold
backbones are sequence-derived predictions, so shape→sequence recovery is
partly circular; ProteinMPNN/LigandMPNN were pretrained on PDB, so absolute
recoveries on PDB complexes (L2) are optimistic — condition *differences*
are the informative result; several layers (L4 composition offsets, L5
priors, L6 composites) use assumed weights and are labelled prototype/null,
correctly.

## Confirmed bugs (full list with evidence in KNOWN_LIMITATIONS.md)

B1 ΔΔG head input-distribution mismatch on live/upload (GNN vs ProteinMPNN
log-odds) — **highest priority**. B2 parser: HETATM ignored (MSE/SEC/PYL
mapping dead code, ligands/cofactors dropped). B3 altloc/occupancy ignored
(last wins; surface double-counts). B4 multi-model files merged. B5 missing
CA silently drops residues and compresses sequence separation; missing N/C/O
silently replaced by CA → degenerate GNN frames. B6 multi-chain: largest
chain only, partner context discarded without warning in live fetch path.
B7 B-factor/pLDDT conflation + burial-threshold inconsistency. B8 design
sampling independent-position + additive ΔΔG over many mutations (epistasis
ignored) + alphabetical-distance "similarity" in mistranslation fraction.
B9 empty precomputed designs vs README claim. B10 robustness: truncated ATOM
lines can crash parser (`line[21]`), O(L²) memory with cap only in app layer,
AlphaFold `pred[0]` fragment/isoform not checked, unpinned dependencies.

## Missing capabilities vs master directive phases 0–7

Phase 0 audit — this doc set (done on delivery). Phase 1 reliability — parser
hardening, B1 fix, tests: **not done** (only connector tests exist).
Phase 2 generalized input — partial: PDB upload + AF/UniProt live, but no
mmCIF, no multi-chain complexes, no ligand-aware live inference, 1,500 cap.
Phase 3 interactive 3D lab — largely done (surface/network/dissect), missing
ligand rendering, selection sync polish, performance for large proteins.
Phase 4 layers L1–L6 — measured prototypes done; not yet one integrated
model (separate heads, assumed-weight composites in L4–L6). Phase 5 design
engine — independent sampling only; no autoregressive live design, no
folding validation loop (AlphaFold/ESMFold rescoring), no constraints
(omit/bias/tied/symmetry). Phase 6 integration — connector schemas exist,
runtime integration does not. Phase 7 deployment/docs — Streamlit app live
per README; docs were scattered across goal reports until this doc set;
licence, versioning, CI missing. Round-4 scale training (other agents) may
change L1/L2/L3/L6 status after this snapshot — re-audit before quoting.
