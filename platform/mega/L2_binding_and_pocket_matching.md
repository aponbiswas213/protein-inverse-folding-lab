# L2 — Binding sites, ligand context, pocket shape matching

**Status:** measured · **Schema:** connector v1.0.0 · Round 4 scale-up numbers pending where stated — not invented.

## Purpose
Test whether knowing what binds in a pocket improves amino-acid prediction at the interface, and whether pockets can be retrieved by shape+chemistry.

## Inputs → outputs (connector messages)
- In: ProteinStructure + BindingContext (ligand atoms, condition on/off/shuffled)
- Out: SequenceProbabilities at interface + pocket retrieval scores
- Neutral-knob rule: disabling this layer must return exactly the layer below; that is what makes off/on/shuffled ablation interpretable.

## Dataset size, source, licence
48 PDB protein-ligand complexes, 587 interface residues (Round 3 L2.1), up from 14 complexes / 101 interface residues. Round 4 target 150-300 complexes pending.

## Model / training / measured results
Interface recovery 65.5% ligand-on vs 49.0% off vs 62.0% shuffled; paired +17.0 pp, 95% CI [+12.7,+21.4], positive 41/48. Most gain is pocket shape/occupancy; element identity adds ~3.7 pp. Pocket retrieval exact-ligand AUROC shape 0.959 / chemistry 0.944 / combined 0.975. Ligand context raises accuracy, not calibration (ECE 0.047 vs 0.045).

## Micro-details
Interface = residue within 5 A of ligand atoms. Shuffled control scrambles element identities keeping atom point cloud — separates shape from chemistry. Chain-A-only handling removes dimer partners; duplicates reduce independent proteins. Recovery is not measured binding affinity.

## Failure modes and limits
Hand-picked complexes; LigandMPNN PDB pretraining leakage; small interface strata per protein.

## Explain-back questions (Apon)
What does the shuffled-ligand control prove that on/off alone cannot? Why is shape worth more than element identity here? Why does accuracy rise but calibration not?

## Traceability
Numbers trace to stage/round reports in `workspace/goals/context-aware-protein-inverse-folding-megaproject/files/` (project-charter, stage1-6, stage3b/4b/5b/6b, round3-*, own-model-gnn). Update this file only from a completed report, never from a running stream.
