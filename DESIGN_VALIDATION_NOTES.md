# Design validation notes (Phase 5, checked 2026-12-19)

## Decision: no folding-validation API is wired into the app

The rule for this phase was: implement an external folding call **only** if a
truly free, no-key API is verified from official documentation. None of the
three candidates meets that bar today, so `design_engine.py` ships a clearly
labelled **self-consistency proxy** instead (see below), and designs remain
"unvalidated candidates" in every label, table and FASTA header. This file is
the evidence, so the decision can be revisited when terms change.

## 1. ESMFold / ESM Atlas (Biohub)

- The legacy free endpoint everyone used to call,
  `api.esmatlas.com/foldSequence/v1/pdb/` (≤400 aa, no key), is **retired**:
  Biohub's official Atlas overview states "The legacy `api.esmatlas.com` API
  is retired and no longer serves requests"
  (https://docs.biohub.ai/learn/guides/esm-atlas, updated 2026-12-15).
  A downstream project reported HTTP 410 from it on 2026-12-17
  (https://github.com/depictio/depictio/issues/1618).
- The replacement **Protein Models API** (ESMFold2 `fold`/`fold_all_atom`,
  ≤768 tokens on-demand, ≤4096 via Batch) **requires an API key**
  (`Authorization: Bearer`, `BIOHUB_API_KEY`) and folds are billed to the
  account (https://docs.biohub.ai/api/protein/models/overview, updated
  2026-12-07; MCP folding tools page likewise says folds are billed).
- The new **ESM Atlas REST API** is public and key-free
  (https://docs.biohub.ai/api/protein/atlas/overview), and the Atlas guide
  says it can "predict an ESMFold2 structure for an amino acid sequence
  (<700aa)". However, the documented REST endpoints are keyed by
  `protein_hash` (lookup / resolve / similarity / batch) — there is **no
  documented endpoint that accepts an arbitrary novel sequence** and returns
  a fold, no published rate limit, and the API is `v1alpha1` ("interfaces may
  change without notice"). Building a validation feature on an undocumented
  hash-lookup behaviour would be guessing, not a verified free API, so it is
  **not implemented**. If Biohub documents a sequence-in fold endpoint with
  terms, this is the first candidate to revisit.
- Local ESMFold/ESMFold2: open weights, but a large GPU model (ESMFold v1 is
  a 3B-parameter ESM-2 stem + folding trunk; ESMFold2 checkpoints are
  ~26 GB). Not feasible inside the Streamlit deployment, and adding it as a
  dependency is out of scope for this phase.

## 2. AlphaFold Server (AlphaFold 3)

- Free, but **requires a Google account**, is **non-commercial only**, and
  outputs may not be used in docking/screening tools or to train
  structure-prediction models. Limits: 5,000 tokens per job, 30 jobs/day,
  minimum chain length 4
  (https://www.ebi.ac.uk/training/online/courses/alphafold/alphafold-3-and-alphafold-server/alphafold-server-your-gateway-to-alphafold-3/).
- There is no public no-key API; automating submissions from the app would
  need the user's own account and would sit badly with the terms. **Not
  implemented.** It remains the recommended *manual* validation route:
  export FASTA from the design studio, submit a handful of top candidates
  by hand, compare pTM/pLDDT and superposition against the target backbone.

## 3. ColabFold

- Free route is a **Google Colab notebook** (needs a Google account; free
  GPU is luck-of-the-draw, ~16 GB ⇒ max length ~2,000 residues per the
  official FAQ). Local `colabfold_batch` needs a CUDA GPU for practical
  prediction (CPU install exists but is slow); the public MMseqs2 MSA server
  asks for serial queries from a single IP; local databases are ~940 GB
  (https://pypi.org/project/colabfold/, v1.6.3).
- Licence: ColabFold code is MIT, but the trained weights it downloads carry
  their own separate licences per model — check before any commercial use.
- Not embeddable in this app (no GPU, no notebook runtime, MSA-server fair
  use). **Not implemented**; recommended manual/batch route for validating
  more candidates than AlphaFold Server's daily quota allows.

## What is implemented instead: self-consistency proxy

`design_engine.self_consistency_proxy()` returns a 0–1 score combining:

| component | weight | meaning |
|---|---|---|
| mean logp under the original probs (normalised vs uniform) | 0.45 | agreement with the inverse-folding probs the design was sampled from |
| neighbour compatibility (heuristic pair potential over the CA graph) | 0.30 | chemically plausible neighbour packing (hydrophobic core, salt bridges, no same-charge/polar clashes) |
| predicted burial consistency | 0.25 | hydrophobic residues at buried positions, polar at exposed ones (burial = neighbour degree/count) |

**This is a proxy, not structure validation.** It never predicts a fold,
pLDDT, TM-score, stability or function; a high value only says the sequence
agrees with the inputs it was sampled from. The label
`self_consistency_proxy (NOT structure/folding validation)` and the
unvalidated-candidate warning travel with every score, table row and FASTA
header. Real validation = fold the exported FASTA with one of the routes
above and compare against the target backbone (e.g. TM-score/RMSD +
pLDDT/pTM), then experiments.

## Benchmark honesty note

Masked refinement improves mean logp and neighbour compatibility over
independent sampling on library probs, and both collapse under the
shuffled-probs control — but refinement also *reduces* between-design
diversity (Gibbs convergence to modes) unless `diversity_weight > 0`.
Numbers: `DESIGN_ENGINE_BENCHMARK.md`; reproduce with
`python3 benchmark_design_engine.py`. None of these numbers say anything
about whether a design folds.
