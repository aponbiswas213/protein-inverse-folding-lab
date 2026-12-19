# L6 — Macroscopic effect: aggregation x exposure, LoF composite

**Status:** prototype (panel-tested, not clinical) · **Schema:** connector v1.0.0 · Round 4 scale-up numbers pending where stated — not invented.

## Purpose
Connect a molecular change to cell-level effect — aggregation, loss/gain of function — with causal caveats.

## Inputs → outputs (connector messages)
- In: MacroscopicEffect inputs: variant, propensity, exposure/RSA, ddG, log-odds
- Out: Coupled aggregation delta, LoF composite, GoF flag
- Neutral-knob rule: disabling this layer must return exactly the layer below; that is what makes off/on/shuffled ablation interpretable.

## Dataset size, source, licence
ClinVar panel 3,197 variants / 40 genes (Round 3); pre-registered panel n=325 (242 pathogenic / 83 benign; LYZ, HBB, TP53, SOD1, TTR) criteria fixed before scoring.

## Model / training / measured results
Aggregation propensity alone AUROC 0.421 (below coin-flip); +exposure coupling 0.669 (delta +0.248); LoF composite 0.755 but -log-odds alone 0.751. Pre-registered macro AUROC 0.790 vs ddG alone 0.795 pooled. Amyloid I56T: intrinsic -0.076 -> coupled +0.423 — destabilised core exposes aggregation surface.

## Micro-details
Risk = propensity x exposure; propensity alone is the Round-1 failure mode. RSA via Shrake-Rupley. Assumed weights labelled; GoF is flag only, no fake score; deletions (CFTR F508del) out of model domain. clinical_claim must stay False in connector.

## Failure modes and limits
Composite barely beats ingredients; ascertainment-biased panels; no conservation/oligomer-aware exposure yet; Round 4 trained mixing weights on held-out genes pending.

## Explain-back questions (Apon)
Why do pathogenic variants lower intrinsic aggregation propensity on average? What does exposure add physically? Why is AUROC 0.79 still not a clinical predictor?

## Traceability
Numbers trace to stage/round reports in `workspace/goals/context-aware-protein-inverse-folding-megaproject/files/` (project-charter, stage1-6, stage3b/4b/5b/6b, round3-*, own-model-gnn). Update this file only from a completed report, never from a running stream.
