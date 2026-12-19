# L3 — Mutation knobs: stability, function, binding

**Status:** trained · **Schema:** connector v1.0.0 · Round 4 scale-up numbers pending where stated — not invented.

## Purpose
Predict what a single amino-acid change does — as separate knobs, never one merged burden scalar.

## Inputs → outputs (connector messages)
- In: MutationEffect inputs: wt/mut, burial, ProteinMPNN log-odds, chemistry
- Out: MutationEffect: ddG, function score, binding ddG
- Neutral-knob rule: disabling this layer must return exactly the layer below; that is what makes off/on/shuffled ablation interpretable.

## Dataset size, source, licence
Stability: Tsuboyama mega-scale 238,203 mutations / 264 proteins, cluster split 202 train / 62 held-out; external FireProt 3,403 / 99 proteins (CC BY 4.0). Function: ProteinGym 5 assays / 11,013 singles. Binding: SKEMPI 2,540 singles / 37 complexes.

## Model / training / measured results
Stability MLP-rich Spearman rho 0.744 held-out, 0.629 FireProt; ridge 0.700/0.601 vs log-odds alone 0.594. Function mean per-assay rho 0.410 leave-one-assay-out (never pool raw DMS). Binding rho 0.506 grouped CV, 0.236 without interface features, chain-alone log-odds -0.031. Stabilising-tail PR-AUC 0.203, P@500 0.416 — shortlist, not finder; stabilising precision/recall 0.36/0.06.

## Micro-details
ddG sign: negative = stabilising, kcal/mol, unit-checked because sources use opposite conventions. log-odds = ln[p(mut)/p(wt)]. 18 features: log-odds + chemistry (charge, Kyte-Doolittle, volume, BLOSUM62, Pro/Gly/Cys/aromatic flags) + burial + interactions. Chemistry carries most unique signal (drop 0.044); surface mutations harder (rho 0.416 vs core 0.757).

## Failure modes and limits
MLP almost never predicts strongly stabilising; CALM1 function assay fails for every model (rho<=0.18); expression head not built; partner-context log-odds missing for binding.

## Explain-back questions (Apon)
Why must stability/function/binding stay separate knobs? What breaks if ddG sign flips? Why is ranking good but stabilising-finding weak?

## Traceability
Numbers trace to stage/round reports in `workspace/goals/context-aware-protein-inverse-folding-megaproject/files/` (project-charter, stage1-6, stage3b/4b/5b/6b, round3-*, own-model-gnn). Update this file only from a completed report, never from a running stream.
