# L5 MEGA — mRNA / omics context (all sublayers consolidated)

Layer: L5 (gene/protein-level context). Connector:
`../connectors/connector_L5_mrna_omics.md` (`l5-connector/1.0.0`).
Pre-registration: `PREREGISTRATION_L5.md` (written before Round-4 scoring).
Code: `download_l5.py`, `analyze_l5.py`, `export_offsets.py`,
`design_eval.py`. Context manifest: `results/joined_context_round4.csv`,
join stats `results/l5_download_stats.json`, offset export
`results/l5_offset_tables.json`.

## Sublayers
### L5-omics reranker (Round 4 decisive test)
Shrunk localization/expression composition prior (γ=0.5, k=200 residues,
pre-registered) reranking **frozen ProteinMPNN unconditional log-probs**,
surface residues primary, 5-fold protein CV ×3 seeds, shuffled-context
control (20 permutations), expression vs localization separate.
- Expanded human set: existing 142 + 520 stride-sampled new reviewed
  human proteins (length 60–400, accession-sorted stride over the
  9,706-protein pool, existing removed) = **662 proteins**, all 520
  AlphaFold downloads succeeded. UniProt context 662/662, localization
  class assigned 569/662, HPA expression joined 622/662, HPA
  immunofluorescence location joined 388/662. Loc groups: membrane 268,
  secreted-nonmembrane 77, neither 317.
- Previous: Stage 5b joint model on weak linear base = null/worse;
  exploratory shrunk prior on weak base 2.7784 vs 2.7818 log-loss
  (142 proteins). Round 3 L5.3 composition testbed: localization
  ΔNLL −0.0033, expression −0.0006 (CI includes 0).
- Round-4 numbers (648 usable proteins, 41,217 surface residues,
  pre-registered γ=0.5/k=200): localization Δlog-loss **−0.00268
  [−0.00388,−0.00143]**, expression −0.00080 [−0.00164,−0.00026],
  both −0.00344; shuffled controls positive. Confirmatory for
  localization by the pre-registered rule. HPA-IF secondary −0.00046
  (CI includes 0); existing-142 subset +0.00072 (heterogeneity warning).
  Full table: Round-4 report + `results/l5_results.json`.

### L5.1 Codon designer (Rounds 1/3)
Fixed AA sequence + Kazusa host usage table → synonymous CDS
(max-usage / pause-preserving). Hosts: E. coli W3110, yeast, human.
Pause placement is host-dependent (4/7 real pauses in E. coli, 1/7 in
yeast/human for lysozyme); designs are host-specific (cross-host
adaptation 0.51–0.82). No expression validation. CDS is output only —
never an inverse-folding input (leakage).

### L5.2 Mistranslation burden (Rounds 1/3)
Substitute-analogue scenario (canavanine-for-Arg; discrimination D,
analogue ratio r, proofreading e) × damage weights. Round-3 v2 replaced
placeholder weights with L3 stability-head calibration:
E[damaging/molecule] 0.266 → 0.012 (P(ΔΔG>2)) at D=12.9, r=1, e=0.
Stability-only; electrostatic/function damage not measured.

## Leakage rules (all L5)
No coding DNA/mRNA, no native codons, no PTM sites or PTM-implying
keywords (whitelist-filtered, asserted), no per-residue topology ranges,
no neighbour AA identities. IDs are join keys only. UniProt localization
is partly sequence-predicted (circularity caveat); HPA immunofluorescence
is the cleaner secondary source.

## Coverage honesty
648 usable human proteins is ~4.6× the previous 142 and above the 500 target,
but it is not the human proteome (~20k reviewed) and not "all proteins".
Length filter 60–400 and reviewed-only sampling bias remain. Scaling to
the full reviewed human proteome is a download/compute exercise
(~9,706 in length range; ~20k total) once ProteinMPNN caching is
parallelised; other species need species-matched localization/expression
resources (HPA is human-only).

## Design / creation link
`design_eval.py`: expected surface composition under membrane/secreted/
neither priors vs base. A membrane-targeted design should sample a
greasier surface; the measured shift size is in `results/design_eval.json`.
Honest limits: independent-position sampling expectation, not
autoregressive design, not validated insertion/folding in a membrane.

## Sources / licences
UniProt REST CC BY 4.0; Human Protein Atlas TSVs CC BY 4.0 (consensus RNA
includes GTEx-derived data under GTEx terms); AlphaFold DB CC BY 4.0;
Ensembl REST (EMBL-EBI terms); Kazusa Codon Usage Database (Nakamura et
al., NAR 28:292, 2000). HPA file hashes in `l5_download_stats.json`.
