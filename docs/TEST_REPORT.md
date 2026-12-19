# Test Report

Audit date 2026-12-19. This audit was **read-only**: no project code,
tests, or training scripts were executed (other agents own `streamlit_app`
and `layers/round4` concurrently, and several scripts download data or
write caches). Test status below is from inspecting test code and recorded
logs/artifacts, not from a fresh run. A fresh test run is a Phase 1 task.

## Existing tests
| Suite | Location | Covers | Last recorded result |
|---|---|---|---|
| Connector tests | `platform/connectors/tests/test_connectors.py` (46 lines) | 9 example payloads validate; example JSON vs JSON Schema (skipped if `jsonschema` absent); 6 negative controls: coding-DNA leakage, probs ≠ 1, wrong ΔΔG sign convention, external-pH-on-cytosol, clinical claim, old schema version | No run log in repo; README documents `python -m connectors.tests.test_connectors` → "ALL CONNECTOR TESTS PASSED" expected. ❓ Not re-run in this audit |

That is the **only** test file in the project (excluding vendored
ProteinMPNN/LigandMPNN and `.venv`). There are no tests for:
- `protein_core.parse_pdb_text` (altloc, HETATM, multi-model, missing
  atoms, multi-chain, truncated lines — bugs B2–B6/B10 would be caught by
  fixtures here);
- GNN NumPy inference parity vs PyTorch `training/gnn/full_model.pt`;
- `predict_ddg` golden values vs `stability_head.json` coefficients;
- design sampler invariants (fixed residues, temperature limits, CDF edge);
- surface mesh sanity (closed manifold, residue mapping);
- app smoke test (library load, upload path, search path with mocked APIs);
- layer pipelines (results are artifacts + logs, not assertions).

## Validation that does exist (research controls, not software tests)
Shuffled-label / permuted-feature / shuffled-condition controls in every
layer (own GNN shuffled 0.0511; L2 shuffled-ligand 0.6201 vs 0.6546; L4
shuffled-Topt ≈ 0; L6 permutation AUROC 0.5005±0.036); batch-equivalence
check `layers/round3/L1/batch_equivalence.json` (3 proteins, diff 0.0);
Kazusa header-sum checks (`results_l51.json`, all `sum_matches_header:
true`); ΔΔG sign unit check (buried LIV→Asp +2.42); stability-head raw vs
standardised formula agreement 5.55e-16 (recorded in the JSON itself);
per-layer run logs (`run_log.txt`, `*.log`) with counts matching metrics
JSONs spot-checked in this audit.

## Recommended Phase 1 test plan (in order)
1. Parser fixture suite: one PDB per bug class B2–B6 + golden parse of
   lysozyme; assert warnings, not silent drops.
2. Golden-value tests: `predict_ddg` on fixed inputs; `gnn_probs` vs
   PyTorch on 3 library proteins (tolerance 1e-5); sampler fixed-residue
   and seed reproducibility.
3. App smoke: headless Streamlit run, library protein load, synthetic
   upload, mocked UniProt/AF responses.
4. Connector tests in CI + schema regeneration diff check
   (`make_schemas.py` idempotence).
5. Artifact regression: headline metrics JSONs schema-checked; docs
   numbers (BENCHMARK_RESULTS) diffed against artifacts in CI.

## Update 2026-12-19 — phases 1–3 integration (fresh run)

The audit above is superseded for `streamlit_app`: parser/retrieval/ΔΔG
core tests and AppTest integration tests now exist and were run fresh
with the project venv (Python 3.12, Streamlit 1.68), network mocked —
no live dependency.

Command: `cd streamlit_app && ../.venv/bin/python -m unittest discover -s tests`

**Result: 62 tests ran, 61 passed, 1 skipped, 0 failures (~44 s).**
The skip is the opt-in live UniProt smoke test
(`PROTEIN_LAB_LIVE_SMOKE=1`).

| Suite | Tests | Result | Covers |
|---|---|---|---|
| `tests/test_protein_input.py` + `tests/test_retrieval_and_ddg.py` | 47 | 46 pass, 1 skip | PDB/mmCIF parsing (multi-chain/model, altloc, insertion codes, missing atoms, ligands/metals/waters, modified/unknown residues, numbering gaps, confidence-source labelling), FASTA/raw sequence validation, upload validation/dispatch, UniProt search/fetch, RCSB + AlphaFold fetch (fixtures), L3 ΔΔG source guard (ProteinMPNN computes, own-GNN unavailable) |
| `tests/test_app_integration.py` (new) | 15 | 15 pass | Streamlit AppTest with `protein_core` network functions mocked: default library render (zero exceptions, `probs_source=proteinmpnn`, pLDDT); every input mode renders (library, UniProt search, direct ID, upload, paste); search name/gene/organism → disambiguation selectbox with nothing auto-selected and fetch disabled until chosen, then AlphaFold fetch of the chosen accession only; direct PDB ID (B-factor labelled, HEM ligand preserved, pocket view); direct UniProt record → AlphaFold offer; direct AlphaFold accession; upload mmCIF/PDB structure, FASTA with accession, `.fa`/`.txt` sequence, invalid file graceful error; multi-chain upload + chain select + residue range; paste arbitrary sequence (stats + honest no-structure-prediction, no fetch offer), paste FASTA with accession → fetch, paste invalid graceful error; all 7 representations and all colour modes render on an own-GNN protein; `probs_source=own_gnn` + ΔΔG-unavailable shown for live/upload paths |

Integration bugs found and fixed during this run: core `LigandInfo`
dropped ligand coordinates (mmCIF/RCSB ligands could not reach the
pocket view — coordinates now preserved, additive); app AA3 map was
overwritten by MSE/SEC/PYL (Lys titled PYL etc. — standard-20 map now);
mutation explorer crashed on non-standard wild-type residues (now
unavailable, labelled); duplicate in-app ΔΔG formula removed in favour
of the single checked core path.

Still not covered: GNN NumPy-vs-PyTorch parity, surface-mesh manifold
sanity, connector tests re-run, live-network smoke (opt-in skip above),
layer pipeline assertions. No deployment was performed.

## Update 2026-12-19 — Phases 4–7
Command: `cd streamlit_app && ../.venv/bin/python -m unittest discover -s tests`
**Result: 148 tests ran, OK (skipped=1 live smoke), ~46 s.** New suites:
layer heads/GNN parity (16), design engine (13), connector runtime (32),
failure isolation (25). AppTest default + Generate-designs click:
0 exceptions; L6 macro metric renders (lysozyme E35A 0.909); ΔΔG +1.05.
