# L1 — Shape → amino acids + calibrated confidence

**Status:** measured + own model trained · **Schema:** connector v1.0.0 · Round 4 scale-up numbers pending where stated — not invented.

## Purpose
Given only backbone geometry, predict per-position amino-acid probabilities, know when to abstain, and train Apon's own explainable model beside ProteinMPNN.

## Inputs → outputs (connector messages)
- In: ProteinStructure + ResidueFeatures (backbone atoms, burial, pLDDT)
- Out: SequenceProbabilities per position + confidence + abstain flag
- Neutral-knob rule: disabling this layer must return exactly the layer below; that is what makes off/on/shuffled ablation interpretable.

## Dataset size, source, licence
Calibration: 320 proteins / 60,536 residues / 8 taxa (Round 3 L1.1). Own MLP/GNN: 705 proteins / 145,257 residues pLDDT>=70, 600 train / 105 val by protein. Round 4 scale-up (thousands of proteins) pending.

## Model / training / measured results
ProteinMPNN unconditional probs: top-1 35.0%, ECE 0.0175; core 58.3% vs surface 23.4%. Per-stratum isotonic calibration ECE 0.0028 (global temperature scaling does not beat uncalibrated). Abstention: 90% accuracy at 12.1% coverage. Own geometric MLP 18.8% top-1 / 53.1% top-5; direction-MLP 19.7%; GNN 19.8% / 55.5% (majority baseline 10.8%). Lysozyme sampled designs 57.4% recovery — different protocol, not comparable to unconditional top-1.

## Micro-details
Burial = Ca neighbours <10 A (neighbors10), core >=18, mid 12-17, surface <12 in lysozyme stats. Core underconfident, surface overconfident — hence per-stratum calibration. pLDDT<50 residues are often disordered/precursor, recovery 13.6% in pilot; filtering is selection, not improvement. No neighbour amino-acid identities in own model.

## Failure modes and limits
Surface positions are genuinely many-to-one: low recovery there does not mean wrong fold. Precursor/signal-peptide contamination (insulin 21.8%). Family-level leakage not yet controlled.

## Explain-back questions (Apon)
Why does shape constrain core more than surface? What does ECE 0.0028 mean in plain words? Why can a non-native surface prediction still fold correctly?

## Traceability
Numbers trace to stage/round reports in `workspace/goals/context-aware-protein-inverse-folding-megaproject/files/` (project-charter, stage1-6, stage3b/4b/5b/6b, round3-*, own-model-gnn). Update this file only from a completed report, never from a running stream.
