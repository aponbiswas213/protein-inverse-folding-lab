# L1 MEGA FILE — inverse folding + calibrated confidence + own model (Round 4)

One bundle for everything L1: dataset (3,223 proteins / 657,942 residues),
scaled own GNN (94,900 params, test top-1 18.8% / top-5 55.5% cluster-split),
ProteinMPNN calibration at scale (609 val+test proteins), design candidates,
connector contracts. Parent report (same numbers, shorter):
`~/workspace/goals/context-aware-protein-inverse-folding-megaproject/files/round4-L1-ownmodel-scale.md`.
GitHub/Streamlit integration is the parent agent's job; `streamlit_app` untouched here.

## Bundle inventory (this directory)

| Path | What |
|---|---|
| `L1_MEGA.md` | This file |
| `manifest.tsv` | All 3,223 proteins: accession, taxon, source cache, PDB/pLDDT paths, sequence |
| `accessions_all.txt` | All 3,223 accessions, one per line ("all the proteins" we used) |
| `dataset_card.json` | Counts, split sizes, coverage vs UniProt totals, licence |
| `collect_summary.json`, `download_failures.json` | Download provenance (2,198 new, 2 failures) |
| `cache/<acc>/` | New AlphaFold PDB + pLDDT for the 2,198 downloaded proteins (resumable) |
| `feature_cache/` | Memmap arrays: X [657942,25], y/keep/neigh10/plddt, graph src/dst/edge (k=24, 27 feats, ~1.0 GB), proteins.json, cache_meta.json |
| `split.json` | Cluster split (4-mer Jaccard >= 0.02): train 2,614 / val 314 / test 295 + audit |
| `scripts/` | collect.py, build_features.py, patch_torsion.py, cluster_split.py, train.py, eval_checkpoint.py, calibrate.py, run_mpnn.py, design.py, figures.py |
| `results/` | Per-arm results/log/checkpoint logits, calibration_*.json, design_results.json, phase1/ phase2/ snapshots |
| `weights/` | Exported weights: own_gnn_scaled_r4.pt (+ _state_dict.npz), own_gnn_oldconfig_r4, own_mlp_r4, weights_metadata.json |
| `designs.fasta` | 456 records: 24 test backbones x (own-GNN + ProteinMPNN designs) + natives |
| `figures/` | model_comparison.png, reliability.png, coverage_accuracy.png |
| `mpnn_cache/` | ProteinMPNN unconditional log-probs for 530 newly run val+test proteins |

Connector contracts (micro-detail interfaces) live in
`../connectors/`: `connector_L1_core.md/.schema.json`,
`connector_L1_to_L2.md/.schema.json`, `connector_L1_to_L3.md/.schema.json`
(version l1-core/1.0.0, l1-to-l2/1.0.0, l1-to-l3/1.0.0; AA order
ACDEFGHIKLMNPQRSTVWY; burial core>=18/mid 12-17/surface<12 neighbours10).

## Reproduce (from this directory, venv at ../../.venv)

```bash
python3 scripts/collect.py                 # resumable download + manifest
python3 scripts/build_features.py          # feature/graph cache (~6 min)
python3 scripts/patch_torsion.py           # torsion fix + equivalence check
python3 scripts/cluster_split.py --threshold 0.02
../../.venv/bin/python scripts/train.py --arm gnn_scaled --epochs 12 --epoch-subsample 0.35
../../.venv/bin/python scripts/train.py --arm gnn_scaled --epochs 8 --epoch-subsample 0.6 --lr 0.001 --init-from results/phase1/gnn_scaled_model.pt
../../.venv/bin/python scripts/train.py --arm gnn_scaled --epochs 6 --epoch-subsample 0.8 --lr 0.0005 --init-from results/phase2/gnn_scaled_model.pt
../../.venv/bin/python scripts/train.py --arm mlp --epochs 20 --epoch-subsample 0.4
../../.venv/bin/python scripts/train.py --arm gnn_old --epochs 10 --epoch-subsample 0.35
../../.venv/bin/python scripts/train.py --arm shuffled --epochs 3 --max-train-proteins 400
../../.venv/bin/python scripts/run_mpnn.py  # ProteinMPNN val+test (resumable)
python3 scripts/calibrate.py --name own_gnn_scaled --val results/gnn_scaled_val_logits.npz --test results/gnn_scaled_test_logits.npz --subset kept
python3 scripts/calibrate.py --name proteinmpnn --val results/mpnn_val_logits.npz --test results/mpnn_test_logits.npz --subset kept
python3 scripts/design.py && ../../.venv/bin/python scripts/figures.py
```

## Full report

**Status: complete as specified below, with honest labels.** Dataset grew
from 320 calibration proteins / 705 own-model proteins to **3,223 proteins /
657,942 residues (497,587 kept at pLDDT ≥ 70)**. A scaled own GNN
(94,900 params, hidden 80, 3 message layers, k=24) was trained against the
old-config GNN (26,180 params, hidden 48, 2 layers) and a summary-feature
MLP on the **same new cluster split** (train 2,614 / val 314 / test 295
proteins; test = 49,759 kept residues, touched only after val checkpoint
selection). ProteinMPNN calibration/abstention was run on all 609 val+test
proteins. Designed sequences were sampled on 24 held-out test backbones.
Mega file: `~/workspace/protein-inverse-folding-lab/layers/round4/L1_ownmodel/L1_MEGA.md`;
code/data: `~/workspace/protein-inverse-folding-lab/layers/round4/L1_ownmodel/`
(`scripts/`, `manifest.tsv`, `accessions_all.txt`, `feature_cache/`,
`results/`, `weights/`, `designs.fasta`, `figures/`). Connector specs:
`~/workspace/protein-inverse-folding-lab/layers/round4/connectors/connector_L1_*.md`
(+ `.schema.json`). `streamlit_app` was not edited.

## Is it large data now? (explicit answer, with numbers)

**Yes for this project and this CPU VM; no, it is not "all the proteins
there are", and it is not ProteinMPNN-scale.**

| | Round 3 L1 calibration | Round 1/2 own model | **Round 4 (this)** |
|---|---|---|---|
| Proteins | 320 | 705 | **3,223** (10.1× / 4.6×) |
| Residues | 60,536 | 145,257 kept | **657,942 total / 497,587 kept** (8.2× / 3.4× kept) |
| Train proteins / kept residues | — (calibration only) | 600 / 122,320 | **2,614 / 398,069** |
| Held-out test | none (5-fold OOF) | 105 val (also used for checkpointing) | **295 test + 314 val, cluster-split** |
| Own-model params | — | 26,180 (GNN) | **94,900** (3.6×) |

Coverage honesty: UniProt reviewed (Swiss-Prot) held **576,073** entries on
2026-12-19 (live REST count), 258,222 of them length 80–300. Our 3,223 is
**0.56% of reviewed UniProt, 1.25% of reviewed 80–300 aa**, and 12.7% of
the 25,314 reviewed 80–300 aa pool across our 8 main taxa. AlphaFold DB
holds >200M predictions. So: largest feasible reviewed set we could
download, featurise and train on this shared CPU VM in this round — not
all proteins. The pipeline is resumable (`collect.py` skips cache), so the
next round can keep growing it taxon by taxon.

## Dataset: source, licence, sampling, filtering

- **Sources/licence:** reviewed UniProt entries (CC BY 4.0, attribution to
  the UniProt Consortium) + AlphaFold DB structure predictions and pLDDT
  (CC BY 4.0, Google DeepMind / EMBL-EBI). New downloads used direct
  `AF-<acc>-F1-model_v6` files with API fallback; reused caches may be
  older AlphaFold versions (mixed-version disclosure).
- **Composition:** 2,198 newly downloaded (275/taxon × 8 taxa, deterministic
  stride over accession-sorted reviewed pools, length 80–300, excluding
  every previously cached accession; 2 download failures, both 404:
  Q8LB80, P01680) + 705 Round-1 training cache + 320 Round-3 L1 cache
  (0 overlap between those two). Taxa totals: human 457, *E. coli* 457,
  yeast 457, *Arabidopsis* 454, fly 315, worm 315, *B. subtilis* 315,
  mouse 314, *Thermus* 139 (from Round-1 cache only).
- **pLDDT filtering (disclosed):** labels/metrics keep residues with
  pLDDT ≥ 70 (497,587 of 657,942; 75.6%). Low-pLDDT residues remain graph
  neighbours but never contribute to loss or headline metrics. All-residue
  numbers are reported separately for ProteinMPNN.
- **Features (leakage rules unchanged):** backbone N/Cα/C/O only; 25 summary
  node features (identical definitions to Round 1 — vectorised rebuild
  verified against Round-1 cached features, max abs diff 6e-8 after fixing
  a torsion off-by-one at 1 residue/protein) + k=24 nearest-Cα graph with
  27 edge features (direction in local frame, backbone pair distances,
  frame alignment, sequence separation). No side-chain atoms, no neighbour
  AA identities, no coding sequence.
- **Split:** MMseqs2 was not available on this VM, so clusters are
  **4-mer Jaccard ≥ 0.02 connected components** (2,494 clusters, largest
  180 proteins — chaining through common domains), assigned whole to
  train/val/test 80/10/10 by kept residues. Audit: max cross-split pair
  Jaccard 0.0199 by construction, but 5,481 cross-split pairs sit at
  J ≥ 0.01, so remote homologues (<~40% identity) can still straddle.
  This is stricter than the old protein-level split, weaker than MMseqs2
  30%-identity or CATH-superfamily splitting. AlphaFold-from-sequence
  circularity and ProteinMPNN PDB pretraining remain as before.

## Own-model results (cluster-split test, kept residues)

Training was CPU-bounded and disclosed: per-epoch subsampling of train
proteins/residues (reshuffled each epoch), class-weighted cross-entropy,
seed 37, best-val-top1 checkpoint. Scaled GNN: phase 1 = 12 epochs × 35%
proteins/epoch (lr 2e-3 cosine), phase 2 = 8 epochs × 60%/epoch (lr 1e-3),
phase 3 = 6 epochs × 80%/epoch (lr 5e-4), each init from previous best;
best val at phase-3 epoch 6. Old-config GNN got
the analogous two phases (10 × 35%, then 6 × 60%). MLP: 20 epochs × 40%
residues/epoch. Neighbour-rank dropout (8 of 24 distance ranks per batch)
during GNN training; evaluation uses all 24 neighbours.

| Model | Params | Val top-1/top-5 | **Test top-1** | **Test top-5** | Test log-loss | Core / Mid / Surface top-1 |
|---|---:|---:|---:|---:|---:|---|
| Majority (always Leu) | — | — | 10.0% | — | — | — |
| Frequency sampling (expected) | — | — | 5.9% | — | — | — |
| MLP summary-only (25 feats) | 45,908 | 16.1 / 49.7 | 15.8% | 49.4% | 2.752 | 18.1 / 13.7 / 15.9 |
| GNN old-config (48-wide, 2 layers) | 26,180 | 17.4 / 53.3 | 17.4% | 53.4% | 2.674 | 19.0 / 15.9 / 17.4 |
| **GNN scaled (80-wide, 3 layers, k=24)** | **94,900** | **18.6 / 55.1** | **18.8%** | **55.5%** | **2.624** | **20.3 / 17.2 / 19.2** |
| Shuffled-label control (scaled arch., 400 prot., 3 ep.) | 94,900 | 4.6 / 25.3 | 4.7% | 25.5% | 2.997 | 4.2 / 4.6 / 5.2 |

Test n = 49,759 kept residues
(core 14,964 / mid 17,455 / surface 17,340). Scaled-GNN test top-1
protein-bootstrap 95% CI [18.4%, 19.2%].

**Deltas.** On the same split/data, scaled beats old-config by
**+1.5 pp top-1 / +2.1 pp top-5** and summary-only MLP by
**+3.0 pp / +6.1 pp** — message passing and scale both earn their keep,
modestly. Against previous rounds the headline is *lower* than Round-2's
19.8% / 55.5% — that is expected and not a regression claim: Round 2 was a
protein-level split (homologues could straddle), 105 val proteins also
used for checkpoint selection, and a different, smaller test mix. Round 4's
18.8% is on a cluster-split, untouched test set 2.2× larger in residues.
The core > surface > mid pattern persists (mid is hardest for our model,
unlike ProteinMPNN's core > mid > surface).

**Controls.** Shuffled labels → chance (top-5 25.5% ≈ 5/20), so no label
leakage. Majority 10.0%, frequency 5.9%. Summary-only MLP is the
no-message-passing ablation at scale. No-direction ablation was not rerun
at scale (Round 2: direction worth +0.8 top-1 inside messages); stated,
not hidden.

## Calibration + abstention at scale

Calibration fitted on **val only**, scored on test. ECE = 10 equal-width
bins. Isotonic log-loss uses the Round-3 redistribution construction
(tiny argmax changes ≤0.1 pp top-1 occur; disclosed).

### Own scaled GNN (test kept, 49,759 residues)

Raw model is **underconfident** (mean conf 16.9% vs 18.8% accuracy;
class-weighted training), all strata need sharpening
(T: core 0.893, mid 0.945, surface 0.916; global 0.918).

| Method | ECE | Log-loss | Core ECE | Mid ECE | Surface ECE |
|---|---:|---:|---:|---:|---:|
| Raw | 0.0187 | 2.624 | 0.0304 | 0.0146 | 0.0155 |
| Global TS | 0.0063 | 2.622 | 0.0161 | 0.0073 | 0.0070 |
| Per-stratum TS | 0.0067 | 2.621 | 0.0120 | 0.0093 | 0.0072 |
| Global isotonic | 0.0048 | 2.622 | 0.0103 | 0.0080 | 0.0105 |
| Per-stratum isotonic | 0.0061 | 2.622 | 0.0088 | 0.0052 | 0.0075 |

Abstention (raw confidence): accuracy at 10/30/50% coverage =
44.9% / 31.4% / 25.8%; 80% accuracy reachable only at 0.89% coverage
(threshold ≈0.58), 90% at 0.33%. Our model knows *something* about where
it is right, but it is nowhere near a selective-prediction instrument —
that contrast with ProteinMPNN below is the honest headline.

### ProteinMPNN unconditional probs (609 val+test proteins; 530 newly run, 79 reused from Round-3 cache)

| Subset | n test residues | Top-1 | Raw ECE | Global TS ECE | Per-stratum TS ECE | Global isotonic ECE | Per-stratum isotonic ECE | Log-loss raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Kept pLDDT ≥ 70 | 49,759 | 43.5% | 0.0177 | 0.0266 | 0.0247 | 0.0050 | 0.0065 | 1.800 |
| All residues | 62,626 | 37.8% | 0.0176 | 0.0253 | 0.0214 | 0.0077 | 0.0066 | 1.991 |

Kept-residue strata top-1: core 59.8%, mid 42.5%, surface 30.3%.
Temperatures (kept): global 0.919; core 0.887, mid 0.914, surface 0.967 —
same sign pattern as Round 3 (core sharpen, surface near-neutral on kept
residues; all-residue surface T = 1.016, softening, as before). TS again
improves log-loss slightly (1.800 → 1.795) while *worsening* ECE;
isotonic is the ECE fix (0.0177 → 0.0050 global). Round-3 comparison:
all-residue top-1 35.0% (320 proteins, 60,536 residues) vs 37.8% here
(295 cluster-test proteins) — different protein mix, not a model change;
raw ECE essentially identical (0.0175 → 0.0176), so Round-3 calibration
conclusions replicate at ~2× the calibration proteins with a true
val→test protocol. Abstention (kept): 80/90/95% accuracy at
30.2% / 19.0% / 12.8% coverage (thresholds ≈0.54 / 0.70 / 0.81);
accuracy at 10/30/50% coverage = 96.9% / 80.2% / 65.8%, AURC 0.312.
Protein-bootstrap 95% CI: top-1 [42.3%, 44.5%], raw ECE [0.015, 0.022].

## Protein design / creation (candidates, not validated proteins)

Independent-position sampling from unconditional per-residue distributions
(**not** autoregressive ProteinMPNN design) on 24 held-out test backbones
(mean pLDDT ≥ 85, length 100–300), 8 samples/model/backbone at T=0.7/1.0
plus argmax; 456 FASTA records in `designs.fasta` (incl. natives),
per-design proxies in `results/design_results.json`. No refold /
self-consistency check was run (no folding model feasible on this CPU
VM) — these are design *candidates* scored by proxies only.

| Designer | Argmax identity | T=0.7 sampled identity | T=1.0 identity | Composition TV vs native (T=0.7) | Cross-model perplexity (T=0.7) |
|---|---:|---:|---:|---:|---:|
| Own scaled GNN | 18.7% | 12.1% | 9.7% | 0.244 | 29.0 (under ProteinMPNN) |
| ProteinMPNN | 44.5% | 37.3% | 30.9% | 0.179 | 13.2 (under own GNN) |

Reading: ProteinMPNN designs stay much closer to native-like sequence
space; own-GNN sampled designs are novel (88% different from native) but
mostly novel in the way noise is novel — high cross-perplexity says
ProteinMPNN finds them implausible for those backbones. Argmax "designs"
are just the recovery predictions restated. Nothing here is a validated
new protein; the next honest step is autoregressive design + refold
self-consistency (e.g. ESMFold/AlphaFold) + stability screening, none of
which this VM round could run.

## Connector files (micro-detail interfaces)

In `layers/round4/connectors/`: `connector_L1_core.md` (per-residue record:
logits vs log-probs vs calibrated confidence, burial definition, pLDDT
handling, leakage rules, versioning), `connector_L1_to_L2.md` (interface
unknown at L1 = null, context on/off/shuffled ablation contract),
`connector_L1_to_L3.md` (log-odds convention, ΔΔG sign, ablation contract),
each with a machine-readable `.schema.json`. AA order everywhere:
`ACDEFGHIKLMNPQRSTVWY`.

## Limitations

- Cluster split is a 4-mer Jaccard approximation, not MMseqs2/CATH;
  remote homologues can straddle (5,481 cross-split pairs at J ≥ 0.01).
- AlphaFold backbones are predicted from the target sequences;
  ProteinMPNN was pretrained on PDB. No number here is a clean
  held-out-family benchmark.
- Training was subsampled per epoch and single-seed; scaled GNN was still
  improving in phase 3, so 18.8% is a lower bound for this architecture
  on this data, not its ceiling. Differences <~0.5 pp should not be
  over-interpreted.
- Sampling bias: stride over accession-sorted reviewed pools, 9 taxa,
  length-filtered; signal peptides/membrane/disordered proteins included
  unfiltered. Mixed AlphaFold versions between reused and new caches.
- Design proxies only; no refold, stability, or experimental validation.
- Calibration thresholds/temperatures are fitted to this taxon/length/
  pLDDT mix; transfer elsewhere is untested.

## Explain-back questions for Apon

1. Our scaled GNN scores 18.8% on the new test set but Round 2's smaller
   GNN scored 19.8% on its validation set. Explain why the lower number
   can be the more honest one — what changed in the split, the test size,
   and checkpoint selection?
2. ProteinMPNN temperature scaling improves log-loss but worsens ECE,
   while isotonic regression fixes ECE. In your own words: what is each
   method fitted to optimise, and which number should you quote when you
   say "the model is 90% sure this residue is leucine"?
3. Own-GNN sampled designs are 88% different from native, ProteinMPNN
   designs 63% different at the same temperature. Why is the *more novel*
   design not automatically the better new protein, and what two checks
   (one computational, one experimental) would you run before calling
   either a created protein?
