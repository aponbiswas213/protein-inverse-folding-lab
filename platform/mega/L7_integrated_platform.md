# L7 — Integrated interactive platform: all proteins

**Status:** prototype instrument, multi-protein build in progress · **Schema:** connector v1.0.0 · Round 4 scale-up numbers pending where stated — not invented.

## Purpose
One platform where any protein can be explored: library, any AlphaFold accession, PDB upload — every number provenance-tagged.

## Inputs → outputs (connector messages)
- In: All connector messages
- Out: Interactive surface/network, residue panel, mutation explorer, layer cards
- Neutral-knob rule: disabling this layer must return exactly the layer below; that is what makes off/on/shuffled ablation interpretable.

## Dataset size, source, licence
AlphaFold DB holds 200M+ predicted structures fetched live by UniProt accession (database scale, not our training size); UniProt search for discovery; RCSB PDB for experimental structures/ligands; user upload for private structures. Curated library precomputed for instant load.

## Model / training / measured results
Lysozyme seed verified live on Streamlit (protein-inverse-folding-lab.streamlit.app) with molecular surface mesh (47,032 vertices), trained ddG wiring, Round 2/3 cards. Multi-protein selector + accession fetch + upload commissioned 2026-12-19, in progress — do not claim shipped until verified.

## Micro-details
Every displayed number tagged trained/measured/prototype/null/assumed. Surface = solvent-excluded mesh, vertex colour by burial, equal 1:1:1 aspect, ground shadow. Signal peptides trimmed or flagged (precursor != mature molecule). Length caps and multi-chain handling stated in UI.

## Failure modes and limits
Single-protein demo was rejected by Apon; dark-theme white-on-white text bug fixed by forced light theme; flat dot model replaced by surface mesh.

## Explain-back questions (Apon)
Which numbers in the app are trained vs assumed? What happens for a protein with no AlphaFold entry? Why trim signal peptides?

## Traceability
Numbers trace to stage/round reports in `workspace/goals/context-aware-protein-inverse-folding-megaproject/files/` (project-charter, stage1-6, stage3b/4b/5b/6b, round3-*, own-model-gnn). Update this file only from a completed report, never from a running stream.
