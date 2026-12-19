# Changelog

All notable changes to the Protein Intelligence & Inverse Folding Lab.
Format: Keep a Changelog style; dates are when work landed in the workspace
(no versioned releases exist yet — first release should tag code + assets +
docs together, Phase 7). Round-4 entries to be added by their owners.

## [Unreleased]
### Added
- Phases 1–3 integration (2026-12-19): generalized input workspace in
  `streamlit_app/app.py` wired to the new core APIs — UniProt
  name/gene/organism search with explicit disambiguation (never
  auto-chooses) then AlphaFold fetch of the chosen accession; direct
  UniProt accession (sequence record + stats + AlphaFold offer), PDB ID
  (RCSB experimental structure, B-factor labelled, ligands preserved into
  the pocket view) and AlphaFold accession (pLDDT labelled); upload
  `.pdb/.ent/.cif/.mmcif/.fasta/.fa/.faa/.txt` via
  `protein_core.load_input_bytes` with graceful validation errors,
  chain/range selection, warnings and structural quality report;
  pasted sequence/FASTA with validation, sequence stats, AlphaFold
  offer only when the header carries a UniProt accession, and an honest
  no-structure-prediction explanation for arbitrary sequences.
  Provenance/evidence labels and quality/warnings shown after every load.
- `streamlit_app/tests/test_app_integration.py`: 15 AppTest integration
  tests, network mocked at the `protein_core` boundary (see
  TEST_REPORT: 62 ran, 61 pass, 1 live-smoke skip).
### Changed
- `probs_source` is now an exact tag everywhere: `proteinmpnn` (library)
  vs `own_gnn` (live/upload). All ΔΔG in the UI goes through the single
  checked core path (`predict_ddg_checked` / `additive_ddg_checked`);
  the duplicate in-app ΔΔG formula was removed, so own-GNN log-odds can
  never silently feed the ProteinMPNN-trained L3 head.
- Confidence labelling keyed off the record `confidence_source`
  (pLDDT / B-factor / unknown) in metrics, colour modes and provenance.
- Structure download: original file for uploads, labelled reconstructed
  PDB for fetched records, FASTA + explanation for library.
- `streamlit_app/README.md` input-mode and deploy file list updated
  (`protein_input.py` + `records.py` are required at deploy).
### Fixed
- Core `LigandInfo` now preserves ligand atom coordinates/names/elements
  (additive), so mmCIF/RCSB ligands reach the pocket view, not only PDB
  HETATM text.
- App three-letter residue map no longer overwritten by MSE/SEC/PYL
  (Lys was titled PYL, Cys SEC, Met MSE).
- Mutation explorer / additive ΔΔG no longer crash on non-standard
  wild-type residues; shown as unavailable with the reason.
- Phase 0 audit doc set in `docs/` (2026-12-19): PROJECT_AUDIT,
  DEVELOPMENT_ROADMAP, ARCHITECTURE, SCIENTIFIC_METHODOLOGY, DATA_SOURCES,
  BENCHMARK_RESULTS, MODEL_CARDS, KNOWN_LIMITATIONS, CHANGELOG,
  TEST_REPORT, REPRODUCIBILITY. Headline numbers verified against
  artifacts; bugs B1–B10 catalogued (B1: ΔΔG head fed GNN log-odds on
  live/upload paths).
- Master directive received 2026-12-19 (`docs/MASTER_DIRECTIVE_LOG.md`):
  phases 0–7, dissect-view edge visibility note, round-4 scale training in
  parallel.

## 2026-12-19 — Round 3 (scaled sublayers) + platform
### Added
- L1 calibration at scale: 320 proteins / 60,536 residues / 8 taxa,
  recovery 0.3501, ECE-10 0.0175, per-stratum isotonic + abstention
  (`layers/round3/L1/`).
- L2 binding at scale: 48 PDB complexes, interface recovery
  65.5/49.0/62.0% (ligand/noligand/shuffled), pocket retrieval AUROC up to
  0.975, interface calibration (`layers/round3/L2/`).
- L3 stability v2: 98-feature ridge (ρ 0.726) + MLP-rich ensemble
  (ρ 0.744 test / 0.629 FireProt), stabilising-tail specialist, group
  decomposition, same 238,203-mutation cluster split (`layers/round3/L3/`).
- L4.1 15-taxa LOSO temperature adapter; L5.1 codon designer (3 organisms),
  L5.2 mistranslation v2 with L3 damage weights, L5.3 omics context join
  (142 human proteins) (`layers/round3/L4L5/`).
- L6 macroscopic sublayers: pre-registered 3,197-variant ClinVar panel,
  AUROC 0.421 → 0.669 → 0.755 (`layers/round3/L6/`).
- Platform contracts: connector schemas v1.0.0 (9 message types, leakage
  validators, tests) + mega docs L0–L7 (`platform/`).
- Streamlit multi-protein platform: 37-protein library (ProteinMPNN probs
  + meshes), UniProt/AlphaFold live fetch, PDB upload with own-GNN NumPy
  inference, molecular surface / residue network / dissect-explode views,
  mutation explorer (ridge-18 ΔΔG), design studio, seven-layer results
  cards (`streamlit_app/`).
- Own models: geometric MLP 18.8%, direction MLP 19.7%, message-passing
  GNN 19.8% top-1 held-out with ablations (`training/`, `training/gnn/`).

## 2026-12-19 — Rounds 1–2 (stages 1–6b)
### Added
- Stage 1 calibration pilot (60 proteins, ECE 0.0236); stage 2 binding
  pilot (14 complexes); stage 3 ΔΔG ridge head (ρ 0.700/0.601) + stage 3b
  function/binding heads; stage 4/4b environment adapter (5 → 15 taxa);
  stage 5/5b mRNA/omics/mistranslation + leakage harness; stage 6/6b
  macroscopic scores + pre-registered 325-variant ClinVar panel
  (macro AUROC 0.7902). Reports in goal workspace `files/stage*.md`.
- Charter + prior-work/leakage audit + data inventory (goal workspace).
- Vendored ProteinMPNN + LigandMPNN (MIT); lysozyme Blender renders;
  early interactive HTML widgets (superseded by Streamlit app).

## Round 4 integration (2026-12-19, not yet deployed by this change)
- App layer cards/provenance updated to Round-4 scale numbers/caveats.
- L3 stability MLP v2 wired into mutation explorer + additive design
  ΔΔG (ProteinMPNN-source only, guard preserved; ridge fallback).
- Optional L4 temperature / L5 localization sampling offsets in design
  studio (default off, exploration-labelled, ProteinMPNN only).
- New assets: stability_mlp_v2.json/.npz, l4/l5_offset_tables.json;
  new module stability_mlp_v2_inference.py.

## Phases 4–7 (2026-12-19, not deployed by this change)
- Scaled GNN NumPy inference wired for live/upload; L6 macro head wired;
  masked-refinement design engine + diversity/omit controls + cached
  design scoring + provenance FASTA; connector validation on ΔΔG path;
  failure isolation + bounded caches; dead RESULTS load removed.
- New modules: gnn_v2_inference, layer_heads, design_engine,
  connector_runtime, failure_isolation; assets gnn_weights_v2.npz,
  macro_head.json; experiments layers/phase6, layers/phase7.
