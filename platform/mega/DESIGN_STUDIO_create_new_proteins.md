# Design studio — create new proteins

**Status:** prototype workflow · **Schema:** connector v1.0.0 · Round 4 scale-up numbers pending where stated — not invented.

## Purpose
Let Apon design NEW sequences for a backbone, filter them through every layer, and export candidates — honestly labelled as hypotheses.

## Inputs → outputs (connector messages)
- In: ProteinStructure (backbone) + fixed positions + optional BindingContext/Environment/Omics
- Out: DesignedProtein candidates + layer scores + FASTA/codon export
- Neutral-knob rule: disabling this layer must return exactly the layer below; that is what makes off/on/shuffled ablation interpretable.

## Dataset size, source, licence
Design models: ProteinMPNN/LigandMPNN sampling (pretrained PDB), own GNN when scaled. Filters: L3 stability/function/binding heads (238k mutations etc.), L5 codon designer (3 hosts).

## Model / training / measured results
Lysozyme proof: 20 designs at temperature 0.1, mean native recovery 57.4%, core 64.5% vs surface 45.0%, consensus 58.1%. No designed protein is experimentally validated; recovery is not function.

## Micro-details
Workflow: choose backbone (library/accession/upload) -> fix catalytic/interface residues -> sample N designs at stated temperature -> score ddG/function/binding/aggregation -> codon-design for host -> export FASTA + provenance JSON (DesignedProtein connector). Backbone inherited: design assumes fold, refolding check (e.g. AlphaFold/ESMFold self-consistency) is a separate validation step, wet-lab testing beyond platform scope.

## Failure modes and limits
Sampling can destroy function while preserving fold; surface designs diverge most; no synthesis/expression guarantee; biosafety: platform is for general protein science, designs are in-silico hypotheses.

## Explain-back questions (Apon)
Why fix catalytic residues during sampling? What does 57.4% recovery not guarantee? Which layer scores would you filter on first, and why?

## Traceability
Numbers trace to stage/round reports in `workspace/goals/context-aware-protein-inverse-folding-megaproject/files/` (project-charter, stage1-6, stage3b/4b/5b/6b, round3-*, own-model-gnn). Update this file only from a completed report, never from a running stream.
