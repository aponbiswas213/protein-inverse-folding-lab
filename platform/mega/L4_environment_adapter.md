# L4 — Environment adapter: temperature first

**Status:** qualified null · **Schema:** connector v1.0.0 · Round 4 scale-up numbers pending where stated — not invented.

## Purpose
Test whether organism environment (optimal growth temperature) shifts amino-acid preferences enough to adjust predictions — and where extrapolation breaks.

## Inputs → outputs (connector messages)
- In: EnvironmentContext (Topt, compartment) + burial + frozen logits
- Out: Adjusted logits, delta-NLL vs layer below
- Neutral-knob rule: disabling this layer must return exactly the layer below; that is what makes off/on/shuffled ablation interpretable.

## Dataset size, source, licence
15 taxa, Topt 8-100 C, 683,034 residues (Round 3 L4.1); Round 2 panel 1,895 proteins / 402,409 residues. Round 4: offsets on frozen ProteinMPNN logits pending.

## Model / training / measured results
Leave-one-species-out validates incl. 100 C Pyrococcus holdout (delta-NLL -0.0196) and 8 C Colwellia (-0.0043), pooled -0.0052 nats/residue, shuffled-Topt ~0. BUT mesophile-only -> thermophile extrapolation still fails (hurts 6/7 thermophiles); Thermus slightly hurt (+0.0018, linear slope saturates). Adapter interpolates, does not invent thermophily.

## Micro-details
Burial-aware logit offsets; lambda=0 means adapter off = layer below (neutral knob). IVYWREL composition rises in thermophiles but with leverage-point caveats. pH: cytoplasmic pH homeostasis means external pH only applies to secreted/periplasmic proteins — compartment labels + cytosolic negative control required, connector enforces this. Pressure deferred: no joinable labelled dataset.

## Failure modes and limits
Extrapolation beyond seen temperatures; GC-content confounding; composition-only testbed until Round 4 logit test.

## Explain-back questions (Apon)
Why does interpolation succeed but extrapolation fail? Why is external pH the wrong variable for cytosolic proteins? What would lambda=0 selected by validation mean?

## Traceability
Numbers trace to stage/round reports in `workspace/goals/context-aware-protein-inverse-folding-megaproject/files/` (project-charter, stage1-6, stage3b/4b/5b/6b, round3-*, own-model-gnn). Update this file only from a completed report, never from a running stream.
