# Model Cards

Snapshot 2026-12-19. Metrics trace to artifacts in `BENCHMARK_RESULTS.md`.

## 1. Own GNN (deployed live/upload inference)
- **Task**: p(amino acid | backbone) per residue, 20 classes.
- **Architecture**: 25 backbone-geometry node features → encoder (25→48,
  GELU, dropout 0.1) → 2 message-passing layers on k=20 Cα kNN graph,
  factorised messages GELU(W_h·h_j + W_e·edge_ij), 27 edge features
  (local-frame direction, distances, backbone pair terms, frame alignment,
  sequence separation), mean aggregation, residual + LayerNorm → head
  48→48→20. 26,180 parameters (`training/gnn/full_results.json`).
- **Training data**: 600 reviewed UniProt proteins (5 taxa), AlphaFold
  backbones, pLDDT≥70 residues only (122,320). Seed 37, lr 3e-3, 16 epochs
  (best = final epoch; undertrained). No side-chain atoms, no neighbour
  identities (leakage rules).
- **Eval**: 105 held-out proteins (22,937 residues), protein-level split
  (not family-level): top-1 **0.198**, top-5 0.5551. Ablations:
  no-direction 0.1905, no-message 0.1791, shuffled labels 0.0511.
- **Deployment**: NumPy export `streamlit_app/assets/gnn_weights.npz`
  (md5 a08d69d0f467461c25ac1bcffc1b6a83), forward pass in
  `protein_core.gnn_probs`. Parity vs PyTorch not tested in-repo.
- **Limits**: far below ProteinMPNN; single seed; AF-backbone circularity;
  silently degraded by missing backbone atoms (B5); its log-odds are **not**
  a validated input to the ΔΔG head (B1).

## 2. Own geometric MLP + direction MLP (baselines, not deployed)
- MLP 25→192→192→20, dropout 0.15, class-weighted CE, 60 epochs, best
  epoch 46: top-1 0.1875 / top-5 0.5309 (`training/results.json`).
- Direction-feature MLP (+35 neighbour-direction aggregates): 0.1971;
  no-direction control 0.1644; shuffled 0.0441
  (`training/gnn/direction_*_results.json`). Lesson: neighbour geometry is
  part of the missing signal; summary features alone plateau ~19%.

## 3. ProteinMPNN vanilla v_48_020 (vendored, MIT)
- **Use**: library unconditional probs (precomputed offline), L3 log-odds
  features, L1 calibration subject. Autoregressive sampling available
  offline; not run at app runtime (PyTorch) and library designs currently
  empty (B9).
- **Measured here**: L1 unconditional recovery 0.3501, ECE-10 0.0175
  (320 proteins/60,536 residues, AF backbones); core 0.583 / surface 0.234.
- **Limits**: pretrained on PDB (absolute numbers optimistic on PDB-like
  inputs); unconditional probs ≠ sampled-design quality.

## 4. LigandMPNN v_32_020_25 (vendored, MIT)
- **Use**: L2 ligand/noligand/shuffled conditions on 48 PDB complexes.
- **Measured here**: interface recovery 0.6546 / 0.4902 / 0.6201 paired;
  interface ECE ~0.047 both conditions. Not deployed in app (no live
  ligand pathway — Phase 2 gap).

## 5. L3 ΔΔG heads
- **Deployed ridge-18**: linear ridge (λ=100), 18 features = ProteinMPNN
  log-odds + chemistry (charge/hydrophobicity/volume/BLOSUM62/Pro/Gly/Cys/
  aromatic) + burial + interactions. Train 178,828 / test 59,375 cluster
  split: test ρ **0.6997**, FireProt ρ 0.6010. Exported as
  `stability_head.json` (standardised + raw coefficients, train mean/SD).
  ⚠️ Valid only with ProteinMPNN log-odds input (B1).
- **Round-3 MLP-rich ensemble** (98 features, not deployed): test ρ 0.7436,
  FireProt 0.6293; ridge-rich 0.7262. Stabilising-tail precision/recall
  poor for all variants — ranking only.
- **L3b function head**: ProteinGym 5 assays LOAO mean ρ≈0.410.
  **L3b binding head**: SKEMPI grouped CV ρ≈0.506 (0.236 without interface
  geometry). Neither deployed in app.

## 6. L4 environment adapter (prototype)
Composition-only burial-aware Topt logit offsets, 15 taxa, LOSO-validated
(pooled ΔNLL ≈ −0.0052 nats/residue per app; per-species table in
`outputs_round2/loso_table_round2.csv`). Not applied to ProteinMPNN logits;
leave-all-thermophiles-out fails. Status: qualified null / prototype.

## 7. L5 codon designer + mistranslation + omics prior (prototype)
Codon designer from Kazusa usage tables (3 organisms, pause-preserving
variant); mistranslation burden with L3-calibrated damage weights
(held-out 59,375 mutations); omics localization prior ΔNLL −0.0033
(exploratory), expression null. Assumed-weight components labelled in-app.

## 8. L6 macroscopic composites (prototype, not clinical)
Assumed-weight LoF + aggregation×exposure composites. ClinVar AUROC:
3,197-variant panel LoF 0.755 (≈ −log-odds 0.751); pre-registered
325-variant panel macro 0.7902 vs ΔΔG-alone 0.7951. Pre-registered,
shuffle-controlled; **never a clinical predictor**.

## 9. Design sampler (app)
Independent per-position sampling from unconditional probs at temperature,
fixed residues overwritten post-hoc, seedable. Scored by identity, mean
logp (same probs — self-score), additive ΔΔG (epistasis ignored).
Candidates require folding validation + experiments; app states this.

## 10. L3 stability MLP v2 (Round 4, wired in app)
3-seed MLP ensemble 98→64→32→1 GELU, rich features (ProteinMPNN
distribution + chemistry + burial/neighbour context). Trained Tsuboyama
238,203 mutations, cluster split; held-out ρ 0.744, FireProt ρ 0.629,
RMSE 0.81 kcal/mol. NumPy export `assets/stability_mlp_v2.{json,npz}` +
`stability_mlp_v2_inference.py`, verified identical to direct inference
(lysozyme E35A +1.05 vs ridge +1.23 kcal/mol). ProteinMPNN log-odds only;
Phase-1 source guard unchanged (own-GNN ΔΔG withheld). Tail compression:
almost never predicts ΔΔG<−0.5.

## 11. L4/L5 offset tables (Round 4, design exploration)
`assets/l4_offset_tables.json` (burial-aware β, λ=0.75, LOSO ΔNLL
−0.00400; mesophile harm + thermophile-extrapolation failure documented)
and `assets/l5_offset_tables.json` (localization prior γ=0.5,
Δlog-loss −0.00268 pre-registered). Applied in design studio only to
ProteinMPNN sampling probs, default off, labelled exploration —
composition shift, not stability/expression proof.

## 12. Scaled own GNN (Round 4, not yet in-app weights)
3,223 proteins / 657,942 residues, cluster split, 18.8% top-1 untouched
test. In-app NumPy GNN remains the 705-protein model (19.8%
protein-level); swapping weights requires re-export + verification.
