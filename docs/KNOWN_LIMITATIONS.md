# Known Limitations & Confirmed Bugs

Audit date 2026-12-19, from code inspection of `streamlit_app/app.py` and
`streamlit_app/protein_core.py` plus layer artifacts. Severity: 🔴 wrong
numbers shown to user · 🟠 silent data mangling · 🟡 robustness/clarity.
Nothing here was fixed in this audit (docs-only task); fixes belong to
Phase 1 (see DEVELOPMENT_ROADMAP.md).

## 🔴 B1. ΔΔG head fed out-of-distribution log-odds on live/upload paths
The deployed ridge-18 head was trained on **ProteinMPNN** unconditional
log-odds: feature definition in `streamlit_app/assets/stability_head.json`
("log p(mut|backbone) − log p(wt|backbone), ProteinMPNN vanilla v_48_020"),
training code `layers/L3_mutation/run_l3.py:83,101,145-162`, train mean
−2.399 / SD 1.943 for `mpnn_logodds`. In the app, `predict_ddg()`
(`app.py:71-96`) receives `log_odds` computed from `P["probs"]` (`app.py:686`),
which is ProteinMPNN only for library proteins; for live AlphaFold fetch and
PDB upload, `process_structure()` sets `probs = pc.gnn_probs(parsed)`
(`app.py:155`) — the own GNN (19.8% top-1 vs ProteinMPNN ~35% unconditional
recovery at L1 scale, different calibration and log-odds scale). The UI
caption still quotes "held-out Spearman ρ = 0.700, external FireProt ρ =
0.601" (`app.py:671-674`) for all paths. Those ρ values do not apply to
GNN-fed predictions; true accuracy there is unmeasured. Same issue in
`additive_ddg()` (`app.py:504-510`) for design/variant scoring.
Fix options: (a) retrain/recalibrate a head variant on GNN log-odds and
label per-path ρ; (b) run ProteinMPNN server-side for live paths;
(c) at minimum, per-path caption + widened uncertainty. Until fixed, treat
live/upload ΔΔG as unvalidated ranking only.

## 🟠 B2. Parser ignores HETATM entirely
`parse_pdb_text()` skips every non-`ATOM` line (`protein_core.py:29-30`).
Consequences: MSE/SEC/PYL residues (normally HETATM) are dropped — their
entries in the `AA3` map are dead code; ligands, cofactors (HEM, FAD…),
modified residues and waters vanish, so uploaded complexes lose exactly the
binding context L2 studies; surface mesh and burial are computed as if the
pocket were empty. No warning is shown.

## 🟠 B3. Altlocs and occupancy ignored
Column 17 (altLoc) is never read; `residues[key]["atoms"][atom] = xyz`
overwrites, so the **last** altloc wins regardless of occupancy, while the
flat `atoms` list accumulates **all** altlocs — surface mesh double-counts
alternate conformations. Zero-occupancy atoms are kept.

## 🟠 B4. Multi-model (NMR) files merged
`MODEL` handling is a no-op (`protein_core.py:27-28`, literal `pass`).
All models merge into one residue dict (last model wins per atom) while the
atom list accumulates every model — coordinates, surface and burial are a
chimera. Should take model 1 (or let user choose) and say so.

## 🟠 B5. Missing atoms handled silently, sequence compressed
Residues without CA are dropped without notice (`protein_core.py:52`), so
missing loops disappear and sequence separation in `features25()`/graph
edges is computed on compressed indices — geometry across a gap is wrong.
Missing N/C/O are replaced by the CA position (`protein_core.py:57-58`),
producing degenerate local frames (v1/v2 ≈ 0) fed to the GNN with no flag;
predictions at such residues are silently degraded. No per-residue quality
mask reaches the UI.

## 🟠 B6. Multi-chain context discarded
Default = largest chain only (`protein_core.py:45-50`); other chains
(partners, antibodies, DNA/RNA — the latter also dropped by AA3 filter) are
discarded. Upload path offers a chain selector (`app.py:566-568`) but still
analyses one chain in isolation: interface residues look like surface,
burial/neighbour counts and GNN probs ignore the partner. Live AlphaFold
fetch is monomer-only by construction. Homo-oligomer symmetry not handled.

## 🟡 B7. B-factor vs pLDDT conflation; burial thresholds inconsistent
Parser stores CA B-factor column as `plddt` unconditionally
(`protein_core.py:40-42,64`); UI labels it "pLDDT / B-factor"
(`app.py:595,664`). For experimental PDBs that column is a B-factor (higher
= more disordered — opposite meaning, different scale); the mean metric is
meaningless without a source flag. Library assets do store true pLDDT
(`build_library.py:135`, B-factor fallback at :142). Separately, burial
colour thresholds in `surface_mesh` (core ≥21, mid ≥15) disagree with app
metrics (core ≥18, surface <12, `app.py:590`) and neither is documented
in-app.

## 🟠 B8. Design studio: independent sampling + additive ΔΔG + fake similarity
`sample_designs()` (`protein_core.py:240-255`) samples each position
independently from unconditional probs — disclosed honestly in the UI
caption (`app.py:707-712`), but designs therefore lack the conditional
consistency of autoregressive ProteinMPNN sampling; fixed residues are
overwritten post-hoc. `additive_ddg()` sums single-mutant ridge predictions
over all mutations — epistasis ignored, extrapolation far outside training
(single mutations) for heavily mutated designs. Mistranslation "similarity"
uses alphabetical index distance, `exp(-|AA.index(mut)-AA.index(wt)|/8)`
(`app.py:688`), which has no chemical meaning; the burden index built on it
is labelled assumed/exploratory, but the similarity term should be replaced
(e.g. BLOSUM/chemistry distance, already available in the stability head
tables). Edge case: float CDF may end <1.0, making sampled index 20 →
IndexError (rare, unguarded).

## 🟡 B9. Precomputed designs absent despite README
All 37 library entries have `"designs": []` (`assets/library/index.json`);
sampling in `build_library.py:170` requires `SAMPLE_DESIGNS=1`. The app
handles empty designs gracefully, but `streamlit_app/README.md` implies
ProteinMPNN designs ship with the library. Either run the sampling or
correct the README.

## 🟡 B10. Robustness / reproducibility gaps
Truncated ATOM lines can crash the parser (`line[21]` unguarded,
`protein_core.py:31`); element fallback takes first alphabetic char
(CA→C etc.). O(L²) distance matrices in parser/features/graph — 1,500 cap
exists only in `app.py:24,152`, not in `protein_core` itself.
`fetch_alphafold()` takes `pred[0]` with no fragment/isoform/version check
and trusts `pdbUrl`; UniProt search has no pagination/reviewed filter.
Dependencies unpinned (`requirements.txt` lower bounds only); no lockfile,
no CI, single test file (connectors only); no root LICENSE; ~3.8 GB of
caches/raw data intermixed with source in `layers/`.

## Scientific limitations (confirmed, mostly already stated by the project)
- Own-model (19.8%) and L1 (35.0%) splits are protein-level, not
  family/cluster held-out; homologue leakage inflates both. GNN best epoch =
  final epoch (16/16) — undertrained; single seed (37) everywhere in
  training, so seed variance is unknown.
- AlphaFold backbones are predictions derived from the target sequence;
  shape→sequence recovery on them is partly circular. pLDDT≥70 filtering
  biases toward ordered, easy regions; signal peptides/propeptides present
  in L1 set (49/9 proteins) without mature-chain trimming.
- ProteinMPNN/LigandMPNN pretrained on PDB: absolute L2 recoveries
  optimistic; only paired condition differences are trustworthy.
- L3 ΔΔG: ranking ρ≈0.70–0.74 but stabilising-tail precision/recall poor;
  Tsuboyama domains are small designed/natural mini-proteins, FireProt
  transfer ρ≈0.60–0.63 shows domain shift; single mutations only.
- L4: composition-only offsets, not yet applied to ProteinMPNN logits;
  leave-all-thermophiles-out fails (interpolation, not invention of
  thermophily); Topt values are literature approximations (human 37 °C is
  body temperature, not growth optimum); pH/pressure/salinity absent.
- L5: codon designer optimises usage-table statistics, not measured
  expression; pause preservation partial (4/7 E. coli, 1/7 yeast/human per
  app); omics context effect tiny (−0.0033 nats) and exploratory.
- L6: assumed-weight composites; AUROC ≈ ΔΔG head alone; ClinVar
  ascertainment bias by gene; **not clinical** under any reading.
- No wet-lab validation of anything; designed sequences are unvalidated
  candidates (app states this). No folding-rescoring loop yet.
- Sampling biases: alphabetical/stride UniProt sampling in training/L1;
  reviewed-only, length-windowed (60–400 / 80–300 aa) — membrane, large,
  disordered and viral proteins underrepresented.

## Round 4 additions
- L1 family split is k-mer cluster approximation (no MMseqs2);
  AlphaFold/ProteinMPNN pretraining leakage disclosed, not eliminated.
- L4 single-λ cold-end harm; leave-all-thermophiles-out still fails —
  offsets must not be sold as thermostability design proof.
- L5 localization annotation circularity not excluded; effect is tiny
  (−0.00268 log-loss) even though pre-registered/confirmatory.
- L6 aggregation term earns nothing in learned model; AUROC 0.844 is
  gene-held-out research performance, not clinical validity.
- Designs from all rounds remain unvalidated candidates (no refold /
  experimental validation); own-GNN designs are novel-like-noise under
  ProteinMPNN cross-perplexity.
- In-app GNN weights lag Round-4 scaled model; L3 MLP tail compression.

## Phases 4–7 additions
- In-app GNN is now the scaled model; still 18.8% cluster-held-out, far
  below ProteinMPNN; ΔΔG/macro remain withheld for own-GNN proteins.
- L3 function/binding: measured ρ only, no coefficients — unavailable.
- Masked refinement is heuristic, reduces diversity without diversity
  weight; proxy is not folding validation; no free no-key folding API.
- Shared representation did not help with saturated burial auxiliary.
- Profile is local shared-VM only; cloud limits documented, not measured.
