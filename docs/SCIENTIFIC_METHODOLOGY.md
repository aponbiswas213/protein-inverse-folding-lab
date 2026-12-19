# Scientific Methodology

How results in this project are produced and what they do/don't mean.
Snapshot 2026-12-19. Numbers: `BENCHMARK_RESULTS.md`. Limits:
`KNOWN_LIMITATIONS.md`.

## Core question & layer decomposition
Given a folded backbone, which amino acids belong at each position — and how
do binding context (L2), mutation consequences (L3), environment (L4),
mRNA/omics/mistranslation (L5) and macroscopic effect (L6) modify that
answer, with calibrated uncertainty (L1) inside one instrument (L7)?
Each layer must beat the layer below in a controlled test (off vs on vs
shuffled) before being called real; null results with clean controls are
reported as results (e.g. L4 qualified null, L5 expression null).

## Leakage rules (project-wide, enforced in connector validators)
Banned as inputs: coding DNA/mRNA sequence, native codons, neighbour
amino-acid identities, PTM sites, gene ID as a feature. Rationale: coding
sequence determines the answer (~4.32 bits/position quantified in L5).
Allowed context: backbone geometry, ligand atoms (L2), environment
variables, expression/localization summaries, codon-usage tables (not the
gene's own codons). Own-model features use backbone atoms only (N/CA/C/O),
no side chains — side-chain atoms would leak residue identity.

## Splits & evaluation protocol
- **L3 ΔΔG**: scaffold/≥40% ungapped-identity clusters, 20% clusters to
  test (202 train / 62 test proteins, seed 20261219); FireProt fully
  external. Metrics: Spearman ρ (primary), Pearson, RMSE/MAE, per-protein
  median ρ, stabilising-tail precision/recall.
- **L3b**: ProteinGym function — leave-one-assay-out, per-assay ρ only
  (raw DMS never pooled across assays); SKEMPI binding — grouped by
  protein pair.
- **L4**: leave-one-species-out with inner-LOSO λ selection (λ never tuned
  on held species); shuffled-Topt negative control; leave-all-thermophiles-
  out as extrapolation stress test (fails — reported).
- **L6**: pre-registration written before scoring (both panels); AUROC
  Mann-Whitney, gene-cluster bootstrap CIs, 1,000-permutation shuffled
  control; per-gene AUROC only where both classes ≥ threshold.
- **L1**: descriptive calibration on 320 proteins (ECE-10, equal-mass ECE,
  Brier, log-loss, reliability bins by burial/pLDDT/taxon); calibration
  fitting uses 5-mer-cluster-aware folds, out-of-fold evaluation;
  abstention = accuracy-vs-coverage, threshold-transfer tested fold→fold.
- **Own models**: protein-level split (600/105, seed 37), exact same
  validation accessions across MLP/direction-MLP/GNN for comparability;
  ablations no_direction / no_message / shuffled-labels.
- **L2**: paired conditions on identical backbones (ligand / noligand /
  shuffled-element), same seed/temperature/designs; interface = residues
  within 5 Å of ligand; retrieval AUROC with shuffle controls.

## Known protocol weaknesses (stated, not hidden)
1. Own-model + L1 splits are **not family/cluster held-out** — homologues
   can straddle train/val; absolute numbers optimistic.
2. AlphaFold backbones are sequence-derived predictions: input shape
   already encodes sequence information (circularity), mitigated only by
   pLDDT filtering and honest labelling. Experimental-structure evaluation
   (L2 PDB complexes) has the opposite issue: ProteinMPNN/LigandMPNN
   pretrained on PDB.
3. Single seed (37 / 20261219) for most training; seed variance unmeasured.
   GNN stopped at epoch 16 = best epoch (undertrained).
4. Sampling frames are convenience samples: reviewed UniProt, length
   windows, alphabetical/stride selection — not proteome-representative.
5. Assumed-weight composites (L4 offsets form, L5 burden, L6 macro weights,
   app burden index) are labelled prototype/assumed wherever shown; they
   are hypotheses with controls, not fitted models.
6. No wet-lab validation anywhere; no clinical interpretation of L6.

## Sign & unit conventions
ΔΔG < 0 stabilising (Tsuboyama source flipped after unit check: buried
LIV→Asp mean +2.42 kcal/mol destabilising in `round3/L3 metrics sign_check`;
FireProt already positive=destabilising, used as-is). Burial = Cα neighbours
<10 Å excl. |i−j|≤1. Interface <5 Å to ligand. Å / °C / kcal·mol⁻¹.
Recovery = top-1 argmax match (unconditional) unless stated as sampled-design
recovery (L2: 4 designs, T=0.1) — the two are not interchangeable.

## Reproducibility stance
Seeds fixed and recorded in artifacts; raw downloads cached with hashes in
places (L3 metrics carry md5s of source zips); resumable collectors;
per-layer README with run command; reports in goal workspace. Gaps:
unpinned dependencies, `/tmp` caches, no CI — see `REPRODUCIBILITY.md`.
