# L2 MEGA FILE — Binding context (ligand-aware inverse folding)

Connector: `l2-binding/1.0` — spec in
`../connectors/connector_L2_binding.md`, schema in
`../connectors/connector_L2_binding.schema.json`.
Full report: `~/workspace/goals/context-aware-protein-inverse-folding-megaproject/files/round4-L2-binding-scale.md`.
This file is the single entry point for the L2 measured artifact:
dataset, coverage, method, headline numbers, designs, and file map.

## What L2 is

Layer 2 measures how much **ligand atoms in the pocket** change
inverse-folding design at the protein–ligand interface, using
LigandMPNN (`ligandmpnn_v_32_020_25`, MIT) under three conditions on
identical backbones: ligand atom-context **on**, atom-context **off**
(clean ablation), and **chemistry-shuffled** ligand (coordinates
permuted among ligand atoms — same steric point cloud, wrong elements).
Interface = chain-A residue with Cα < 5 Å from any ligand heavy atom.
Sampling: seed 37, T=0.1, 4 designs/protein/condition. No model was
trained in this layer; the artifact is a controlled measurement plus
designed sequences. (Training our own inverse folder is L1's artifact;
L2's job is the binding-context effect size with controls.)

## Dataset (all complexes used)

`dataset_manifest.csv` — one row per complex: PDB ID, ligand code,
ligand atoms, residues, interface residues, stratum, resolution,
release date, method. Summary:

| Stratum | n | Residues | Interface | Distinct ligands | Source |
|---|---|---|---|---|---|
| round3_48 | 48 | 10,178 | 587 | 25 | Round-3 classic complexes, reused read-only |
| rcsb_2023plus | 136 | 34,633 | 1,374 | 115 | RCSB systematic sample, release ≥2023-01-01 |
| round3_pool | 16 | 4,096 | 162 | 16 | Round-3 pool passers, deduplicated |
| **Total** | **200** | **48,907** | **2,123** | **141** | 48,886 residues / 2,122 interface analysed |

Filters (all strata): chain A only, 60–400 residues, largest
non-solvent/non-ion HETATM group ≥8 heavy atoms, ≥5 carbons, within
5 Å of chain-A Cα, interface ≥4 residues, incomplete-backbone residues
dropped. RCSB stratum additionally: X-ray, resolution ≤2.5 Å (selected
median 1.81 Å), exactly 1 protein polymer entity, ≥1 nonpolymer entity.
Sampling: 23,097-entry universe → shuffle seed 37 → 600 candidates
fetched → 212 passed → selection by ligand-code round-robin (cap 8/code
among new) with greedy sequence dedup (3-mer Jaccard >0.50 vs kept set
skipped; **121 near-duplicates removed**; no pair among the 152 new
complexes exceeds Jaccard 0.30). Failures: 168 mmCIF-only (no PDB
format), 91 length, 97 no qualifying ligand, 29 interface <4, 3 size.
Data licence: RCSB PDB / wwPDB archive (CC0); model MIT.

## Coverage vs PDB totals (honest)

RCSB counts, 2026-12-19: X-ray entries 210,198; X-ray with ≥1
nonpolymer entity 173,132; all methods with ≥1 nonpolymer 200,472;
entries matching our full filter set (all years) 118,927; matching and
released ≥2023: 23,097. Our 200 complexes are **0.17%** of the
filter-matching universe; the 136 recent ones are 0.59% of theirs.
This is a powered measurement sample, **not** "all proteins" and not a
training corpus. Scaling to the full filter-matching set at the
observed rate (~46 min MPNN wall for 152 complexes × 3 conditions on
this shared CPU, plus fetch/parse) would be roughly 700× the compute —
feasible only with mmCIF parsing, batched inference, and a GPU or a
long CPU campaign; the paired-effect CI would shrink from ±2.2 pp to
~±0.1 pp, which would not change any conclusion. The valuable scale-up
is diversity (more ligand classes, membrane proteins, cryo-EM,
multi-chain interfaces), not raw count.

## Headline measured results

- Interface recovery (200 complexes): **62.6% ligand-on / 47.2% off /
  58.6% shuffled**. Paired ligand−noligand **+15.3 pp [95% CI
  +13.2, +17.5], 164/200 positive**; shuffled−noligand +11.3 pp
  (shape/occupancy); ligand−shuffled **+4.0 pp [+2.9, +5.2]**
  (element chemistry). Non-interface gain only +0.9 pp — localised.
- 2023+ stratum alone (leakage-reduced): +14.6 pp [+12.0, +17.4],
  111/136 positive. Legacy round-3 subset reproduces +17.0 pp exactly.
- No-homologue subset (172 proteins): +14.5 pp [+12.2, +16.8].
- Calibration at interface (T=1 recovered): ECE 0.039 ligand vs 0.050
  off; Brier 0.484 vs 0.650; native NLL 1.228 vs 1.749.
- Pocket retrieval (200 pockets, descriptors from pocket residues
  only): exact-ligand combined AUROC **0.903** (shape 0.882, chemistry
  0.798, sequence 0.682; shuffle ≈0.499; no-homolog 0.890; top-1
  0.40). Ligand-class combined AUROC 0.780. Down from 0.975 at n=48 —
  deduplication and diversity removed easy positives.
- Designed sequences: 24 pockets × (4 ligand-on + 4 context-off) in
  `designs/designed_sequences.fasta`; mean interface recovery 60.1%
  vs 42.6%. Proxy only, not validated binders.

## Leakage disclosure

LigandMPNN was pretrained on PDB structures. Legacy strata were very
likely in training; the 2023+ stratum post-dates training but its
proteins' homologues may not. Absolute recovery is optimistic; paired
condition differences on identical backbones are the defensible claim.
Any downstream use (Streamlit, GitHub, papers) must carry this
disclosure — see connector spec.

## File map

```
L2_binding/
  L2_MEGA.md                  this file
  dataset_manifest.csv        all 200 complexes/ligands
  scripts/prep.py             RCSB sample, filters, dedup, inputs
  scripts/run_mpnn.py         wave runner, per-complex cache, 3 conditions
  scripts/analyze.py          recovery, paired bootstrap, calibration
  scripts/retrieval.py        pocket shape/chemistry retrieval + controls
  scripts/metadata.py         resolution/release via RCSB GraphQL
  scripts/designs.py          designed-sequence FASTA extraction
  inputs/manifest_all.json    200 complexes (incl. round3 paths)
  inputs/manifest_new.json    152 new complexes
  inputs/*.pdb                cleaned chain-A+ligand, *_shuffled controls
  pdbs/                       cached source PDBs (600 candidates)
  outputs/{ligand,noligand,shuffled}/stats/*.pt   152×3 LigandMPNN stats
  results/summary.json        recovery/paired/calibration (exact n=200)
  results/retrieval.json      AUROC/top-k/shuffle/homolog-exclusion
  results/prep_audit.json     sampling funnel + dedup log
  results/metadata.json       per-complex resolution/release
  results/residues.csv        per-residue × condition recovery
  designs/designed_sequences.fasta   192 designs + 24 native refs
  designs/design_summary.json        per-design proxy metrics
../connectors/connector_L2_binding.md          micro-detail spec
../connectors/connector_L2_binding.schema.json machine-readable schema
```

## Reproduce / extend

```
.venv/bin/python scripts/prep.py       # resumable; pdbs/ cache reused
.venv/bin/python scripts/run_mpnn.py   # resumable per complex; waves of 32
.venv/bin/python scripts/analyze.py
.venv/bin/python scripts/retrieval.py
.venv/bin/python scripts/designs.py
```
(run from this directory with the lab venv; round-3 inputs/stats are
read-only dependencies via absolute paths in `manifest_all.json`.)

## Known limits / next scale steps

Chain-A-only (oligomer interfaces incomplete), X-ray ≤2.5 Å recent
stratum, PDB-format bias (mmCIF-only excluded), 4 designs/protein,
recovery≠binding, pocket defined from bound ligand for retrieval.
Next honest scale steps: mmCIF parser to remove format bias; multi-chain
interfaces; blind pocket detection for retrieval; structure-prediction
validation of designs before any binder claim.
