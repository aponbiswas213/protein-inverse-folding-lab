# Development Roadmap — Master Directive Phases 0–7

Directive received 2026-12-19 (`docs/MASTER_DIRECTIVE_LOG.md`): audit,
reliability, generalized input, interactive 3D lab, layers L1–L6, design
engine, integration, deployment/docs. Status as of audit 2026-12-19.
Round-4 scale training runs in parallel (other agents) and may advance
Phase 4/5 items; re-check before planning on these statuses.

## Phase 0 — Audit & persistent docs · ✅ DONE (this doc set)
Deliverables: PROJECT_AUDIT, DEVELOPMENT_ROADMAP, ARCHITECTURE,
SCIENTIFIC_METHODOLOGY, DATA_SOURCES, BENCHMARK_RESULTS, MODEL_CARDS,
KNOWN_LIMITATIONS, CHANGELOG, TEST_REPORT, REPRODUCIBILITY in `docs/`.
Exit criterion met: every headline number traced to an artifact; bugs B1–B10
catalogued with file/line evidence.

## Phase 1 — Reliability · 🔴 NOT STARTED (highest priority)
1. Fix B1: per-path ΔΔG validity — retrain/recalibrate head on GNN log-odds
   (measure its ρ on same cluster split) or serve ProteinMPNN for live
   paths; label ρ per pathway in UI until then.
2. Parser hardening (B2–B6, B10): HETATM policy (keep MSE/SEC/PYL + ligands
   as context, warn on drops), altloc by occupancy, first-model-only,
   missing-atom quality mask surfaced in UI, multi-chain handling with
   partner-aware burial, truncated-line guards, mmCIF support decision.
3. B-factor/pLDDT source flag (B7); unify burial thresholds.
4. Tests: parser fixtures (altloc/multi-model/HETATM/missing-CA/multi-chain),
   GNN NumPy-vs-PyTorch parity, ΔΔG head golden values, design sampler
   invariants; CI on push. Currently 1 test file (connectors).
5. Pin dependencies (lockfile), add root LICENSE, separate caches/raw data
   from source (gitignore + data manifest with hashes).

## Phase 2 — Generalized input · 🟠 PARTIAL
Done: library, UniProt search → AlphaFold fetch, PDB upload + chain/range.
Missing: mmCIF; multi-chain complexes as first-class input; ligand-aware
live inference (LigandMPNN path); sequence-only input via folding API
(ESMFold/AlphaFold) with clear provenance; >1,500-residue handling
(domain split / CA-only mode / server-side meshing); accession
fragment/isoform disambiguation; offline/error states for API failures.

## Phase 3 — Interactive 3D lab · 🟢 MOSTLY DONE
Done: molecular surface, residue network, dissect/explode with backbone/
neighbour/disulfide strings + ghost, hover residue identity, colour modes.
Missing: ligand/cofactor rendering (blocked on B2), partner-chain rendering,
selection sync between 3D/sequence/mutation panels, measurement tools
(distance/angle), export (PNG/PDB of dissected state), performance budget
for large meshes, mobile layout check.

## Phase 4 — Layers L1–L6 · 🟢 MEASURED PROTOTYPES, 🟠 NOT ONE MODEL
Done (round-3 scale): L1 calibration/abstention (320 proteins), L2 binding
context + pocket retrieval (48 complexes), L3 ΔΔG/function/binding heads
(238,203 mutations), L4 temperature adapter (15 taxa LOSO), L5 codon/
mistranslation/omics (leakage-banned), L6 ClinVar composites (pre-registered).
Next: family/cluster held-out splits for own model + L1; multi-seed training;
deploy MLP-rich ΔΔG or justify ridge; L4 offsets on real MPNN logits + pH
with compartment labels; L5 measured-expression validation; L6 trained
(not assumed-weight) composite with gene-held-out evaluation; round-4
scale-up integration once those agents report.

## Phase 5 — Design engine · 🟠 PROTOTYPE
Done: independent-position sampling (temperature/fixed/seed), variant
builder, FASTA export, identity/logp/additive-ΔΔG scoring, honest
unvalidated-candidate labelling.
Missing: autoregressive sampling live (ProteinMPNN/LigandMPNN server-side
or distilled), constraints (omit/bias/tied positions/symmetry/fixed
backbone regions), multi-objective ranking (stability + binding +
environment + codon), folding validation loop (ESMFold/AF rescore + RMSD/
pLDDT of designs), diversity/clustering of design sets, ship or retract
precomputed library designs (B9).

## Phase 6 — Integration · 🟠 CONTRACTS ONLY
Done: connector schemas v1.0.0 + validators + leakage ban-list + tests;
mega docs per layer.
Missing: runtime wiring (app/layers actually exchange connector messages),
provenance as data (model version, input source, per-path validity — fixes
B1 class of bug), unified context object (environment/binding/omics inputs
feeding one prediction), API surface beyond Streamlit.

## Phase 7 — Deployment & docs · 🟠 PARTIAL
Done: Streamlit app deployed (per `streamlit_app/README.md`:
protein-inverse-folding-lab.streamlit.app; repo
github.com/aponbiswas213/protein-inverse-folding-lab — live state not
re-verified in this audit), this doc set, goal-workspace reports.
Missing: versioned releases + changelog discipline (started in
CHANGELOG.md), licence/attribution page (data + vendored models), uptime/
error monitoring, usage analytics respecting privacy, contributor guide,
re-audit after round-4 lands.

## Suggested order
Phase 1 items 1–4 → Phase 5 autoregressive + folding loop (biggest claim
gap) → Phase 2 mmCIF/multi-chain/ligand → Phase 4 family splits + multi-seed
→ Phase 6 runtime connectors → Phase 7 release hygiene. Do not scale layers
further until B1 and parser bugs are fixed: bigger numbers on a leaky seam
are worth less than correct numbers on the current scale.

## Round 4 status update
Scale-up done per layer (see BENCHMARK_RESULTS Round 4): L1 3,223
proteins cluster-split, L2 200 complexes, L3 function/binding scaled +
MLP v2 exported/wired, L4 decisive MPNN-logit test, L5 pre-registered
confirmatory prior, L6 learned gene-held-out weights. Remaining:
export/verify scaled GNN weights for in-app inference; MMseqs2 family
split; autoregressive design + folding validation loop; L4 λ(Topt)
fix for cold-end harm; deploy Round-4 app/docs to GitHub/Streamlit.

## Phases 4–7 status update (2026-12-19)
- Phase 4: scaled GNN exported to NumPy and wired for live/upload
  (parity max prob diff 3.9e-07; held-out 18.81% reproduced exactly);
  L6 learned macro head wired (AUROC 0.846, not clinical); L2 interface
  helper with provenance; L3 function/binding heads documented
  unavailable (no coefficients saved; refit recipe recorded).
- Phase 5: masked-refinement design sampler wired (heuristic neighbour
  term, benchmarked vs independent + shuffled control); folding
  validation documented unavailable as free no-key API (ESMFold legacy
  retired, AlphaFold Server/ColabFold manual); self-consistency proxy
  labelled not-validation.
- Phase 6: shared-vs-independent test done — honest null/negative
  (shared −0.0028 AA top-1 at equal width; burial aux saturated);
  connector runtime validation wired into ΔΔG path.
- Phase 7: local profile done (AppTest rerun 0.97 s, bare app 204 MB;
  additive ΔΔG panel recompute was biggest cost — design rows now
  cached at generation); failure-isolation helpers wired (safe ΔΔG/
  additive/macro/design, optional media, bounded caches, offset warning).
Remaining: MMseqs2 split, autoregressive design, manual folding
validation route, harder-aux shared-representation follow-up, L3
function/binding refit+export, cloud profiling, deployment (parent).
