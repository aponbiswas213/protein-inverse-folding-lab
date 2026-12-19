# L4 MEGA — Environment / temperature adapter (all rounds consolidated)

Layer: L4 (environment conditioning). Connector: `../connectors/connector_L4_environment.md`
(`l4-connector/1.0.0`). Report: `round4-L4L5-scale.md` in the goal files folder.
Code: `analyze_l4.py`, `mpnn_cache.py`, `manifests.py`, `export_offsets.py`,
`design_eval.py` (this folder). Offset export: `results/l4_offset_tables.json`.

## What L4 is
A burial-aware logit offset that conditions a frozen inverse folder on the
host organism's optimal growth temperature (Topt, °C):
`offset[burial,aa] = lambda * beta[burial,aa] * ((Topt-37)/10 - zbar[burial])`,
added to ProteinMPNN unconditional log-probs, then renormalised.
Beta is the residue-weighted slope of per-species amino-acid log-frequency
vs temperature, fitted on training species only. Burial classes:
surface/mid/core = Cα neighbours within 10 Å (<12 / 12–17 / ≥18, |i−j|>1).
Residues with AlphaFold pLDDT < 70 are excluded everywhere.

## Taxa / Topt manifest (15 taxa, 8–100 °C)
| Species | Taxon | Topt °C | Proteins in panel | Source cache |
|---|---|---:|---:|---|
| Colwellia psychrerythraea 34H | 167879 | 8 | 120 | round2 |
| Pseudoalteromonas translucida TAC125 | 326442 | 15 | 120 | round2 |
| Arabidopsis thaliana | 3702 | 22 | 140 | round1 training |
| Saccharomyces cerevisiae | 559292 | 30 | 142 | round1 training |
| Deinococcus radiodurans R1 | 243230 | 30 | 119 | round2 |
| Bacillus subtilis 168 | 224308 | 32.5 | 118–120 | round2 |
| Homo sapiens | 9606 | 37 | 141–142 | round1 training |
| Escherichia coli K12 | 83333 | 37 | 142 | round1 training |
| Geobacillus kaustophilus HTA426 | 235909 | 60 | 120 | round2 |
| Acetivibrio thermocellus ATCC 27405 | 203119 | 60 | 120 | round2 |
| Thermus thermophilus HB8 | 300852 | 70 | 139 | round1 training |
| Thermotoga maritima MSB8 | 243274 | 80 | 120 | round2 |
| Saccharolobus solfataricus P2 | 273057 | 80 | 120 | round2 |
| Aquifex aeolicus VF5 | 224324 | 85 | 117–119 | round2 |
| Pyrococcus furiosus DSM 3638 | 186497 | 100 | 119–120 | round2 |

Panel total 1,903 proteins before pLDDT filtering (1,895 with ≥1 confident
residue in Round 2; 402,409 confident residues). Topt citations and caveats
(approximations for Deinococcus, B. subtilis midpoint, Saccharolobus
80 vs 85 °C, Aquifex 85–90 °C; Saccharolobus acidophile confound; GC-content
and phylogeny confounds) are in `stage4b-more-taxa.md` §1/§6. Sampling:
UniProt reviewed, length 60–400, accession-sorted stride sample.
Licences: UniProt CC BY 4.0, AlphaFold DB CC BY 4.0; Topt values are cited
facts, no TEMPURA/BacDive bulk data redistributed.

**Coverage honesty:** 15 taxa is not "all proteins there are". It is a
temperature-stratified panel spanning psychrophiles to hyperthermophiles
across Bacteria, Archaea, and three eukaryotic lineages. Scaling to
thousands of taxa needs a bulk Topt database join (TEMPURA has 8,639
prokaryote strains) plus ortholog/function-mix control and GC
stratification — listed as future work, not claimed here.

## Round history (delta vs layer below, each round)
- Round 1 (5 taxa, composition testbed): thermophile extrapolation null,
  inner LOSO switched adapter off (λ=0) for held-out Thermus.
- Round 2 / Stage 4b (15 taxa, 1,895 proteins, 402,409 residues,
  composition+burial testbed): LOSO pooled ΔNLL −0.0052, Pyrococcus
  (100 °C) −0.0196, λ=0.75 every fold, shuffled-Topt null;
  leave-all-thermophiles-out still fails (hurts 6/7).
- Round 3 L4.1 (15 taxa × 200 proteins, 683,034 residues, sequences only):
  LOSO pooled −0.0048; mesophile-only extrapolation still fails.
- Round 4 (this round): same 15-taxa panel, offsets applied to **frozen
  ProteinMPNN v_48_020 unconditional log-probs** — the charter form.
  Balance-capped 117/taxon: **1,755 proteins, 373,184 residues**.
  LOSO pooled ΔNLL **−0.00400 [−0.00462,−0.00336]** (base NLL 1.6437,
  top-1 48.46%→48.55%), λ=0.75 inner-selected every fold, shuffled-Topt
  null, wrong-temperature +0.00325. Thermophiles −0.0123,
  hyperthermophiles −0.0192, Pyrococcus −0.0269; **mesophiles +0.0034
  (hurt at pooled-optimal λ)**. Leave-all-thermophiles-out still fails
  (+0.00180 pooled). Full table: Round-4 report + `results/l4_results.json`.

## Design / creation link
`design_eval.py` + `results/design_eval.json`: expected composition of
independent-position sampling from offset probs vs design Topt
(IVYWREL/hydrophobic/charged fractions), compared with native mesophile /
thermophile composition. Honest limits: independent-position sampling is
not autoregressive ProteinMPNN design; composition shift is not a
stability measurement; no wet-lab validation. Creating genuinely new
thermostable proteins needs autoregressive sampling with the offset as a
bias, structure/stability scoring (e.g. L3 head), and experimental testing.

## Known failure regimes (do not sell past these)
1. Mesophile-only training → thermophile prediction: fails every round.
   Thermophile anchors in training are necessary; validated regime is
   interpolation + modest extrapolation beyond the anchored range.
2. Linear-in-Topt beta vs saturating composition above ~70 °C
   (Thermus IVYWREL exceeds Pyrococcus).
3. GC content / phylogeny / pH / salinity confounds uncontrolled.
4. AlphaFold structures are sequence-derived; burial carries indirect
   sequence information (inflates all conditions roughly equally).
