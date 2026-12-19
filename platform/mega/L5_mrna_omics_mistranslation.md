# L5 — mRNA, omics context, mistranslation

**Status:** prototype (measured, joint model null) · **Schema:** connector v1.0.0 · Round 4 scale-up numbers pending where stated — not invented.

## Purpose
Use legitimate non-coding context — localization, expression, codon rhythm, tRNA competition — without leaking the amino-acid answer.

## Inputs → outputs (connector messages)
- In: OmicsContext (localization, expression, host, substitute scenario) + designed sequence
- Out: Codon design, reranked probabilities, mistranslation burden
- Neutral-knob rule: disabling this layer must return exactly the layer below; that is what makes off/on/shuffled ablation interpretable.

## Dataset size, source, licence
Codon tables: E. coli W3110 1,372,057 codons + yeast + human (Kazusa). Omics join: 142 human proteins, HPA RNA 142/142, UniProt localization 132/142. Mistranslation: lysozyme + canavanine positive control (discrimination D=12.9 and 485 in literature).

## Model / training / measured results
Codon designer cross-host adaptation 0.51-0.82; pause sites preserved 4/7 E. coli, 1/7 yeast/human. Omics joint model made held-out prediction worse; expression clean null; shrunk localization prior delta-NLL -0.0033 exploratory, shuffled +0.0012. Mistranslation with L3 damage weights: Round-1 placeholder overstated stability damage ~5-22x; negative controls exactly 0. Canavanine r=1: 0.79 substitutions/molecule, P(>=1 damaging)=0.56 in Round-1 parameterisation.

## Micro-details
Leakage ban enforced in code: coding sequence, native codons, PTM sites, gene ID as feature forbidden (connector FORBIDDEN_LEAKAGE_FIELDS). Synonymous codons affect ribosome speed/co-translational folding — not silent. BMAA-for-serine disputed, no parameter assigned. Substitute competition rises with ratio/similarity, falls with proofreading.

## Failure modes and limits
No trained omics reranker on strong ProteinMPNN baseline yet (Round 4 pending); UniProt localization partly sequence-predicted (circularity); codon designer expression prediction unvalidated.

## Explain-back questions (Apon)
Why does coding sequence leak but expression not? How can synonymous codons change folding? Why did the joint omics model lose to the layer below?

## Traceability
Numbers trace to stage/round reports in `workspace/goals/context-aware-protein-inverse-folding-megaproject/files/` (project-charter, stage1-6, stage3b/4b/5b/6b, round3-*, own-model-gnn). Update this file only from a completed report, never from a running stream.
