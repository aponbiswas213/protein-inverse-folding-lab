# L0 — Prior work, data inventory, leakage protocol

**Status:** done (documents) · **Schema:** connector v1.0.0 · Round 4 scale-up numbers pending where stated — not invented.

## Purpose
Freeze what is already solved, what the defensible gap is, and which inputs are forbidden, before any training.

## Inputs → outputs (connector messages)
- In: Literature + dataset catalogue
- Out: Frozen design, forbidden-input list, connector contracts
- Neutral-knob rule: disabling this layer must return exactly the layer below; that is what makes off/on/shuffled ablation interpretable.

## Dataset size, source, licence
Documents: layer0-prior-work-audit.md, data-inventory.md (24 sources), project-charter.md in goal files. No training set.

## Model / training / measured results
Inverse folding itself is solved as a tool (ProteinMPNN, ESM-IF1, LigandMPNN). Gap = leakage-controlled, calibrated, per-layer incremental value: what does each context add, measured off vs on vs shuffled on held-out proteins?

## Micro-details
Coding DNA/mRNA leaks 4.32 bits/position (codon determines amino acid) and is banned as inverse-folding input. Phospho-site identity leaks 2.74 bits. Gene-level expression leaks 0 bits/position and is legitimate context. AlphaFold backbones are derived from sequence; ProteinMPNN pretrained on PDB — absolute recovery optimistic, condition differences informative. Splits protein/cluster-level, family-level pending Round 4.

## Failure modes and limits
Claiming novelty for inverse folding itself; training on coding sequence; random splits with homologues straddling train/test.

## Explain-back questions (Apon)
Why is shape->sequence not new, and what exactly is our gap? Which inputs leak the answer and by how many bits? Why are condition differences more trustworthy than absolute recovery?

## Traceability
Numbers trace to stage/round reports in `workspace/goals/context-aware-protein-inverse-folding-megaproject/files/` (project-charter, stage1-6, stage3b/4b/5b/6b, round3-*, own-model-gnn). Update this file only from a completed report, never from a running stream.
