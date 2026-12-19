# Mega architecture — context-aware protein inverse-folding platform

**For Apon Biswas.** Shape in, amino acids out — then measure, layer by
layer, what binding, mutation, environment, mRNA/omics and macroscopic
context actually add. Interactive platform for **as many proteins as
possible**, plus a design studio to **create new proteins**. Every layer
must beat the layer below it in a controlled test (off vs on vs shuffled,
held-out proteins); null results with clean controls count as success.

## System overview

```
                 ┌─ curated library (precomputed, instant)
  ALL PROTEINS ──┼─ UniProt search → AlphaFold DB accession fetch (200M+ predicted structures)
                 ├─ RCSB PDB id (experimental structure + ligands)
                 └─ PDB upload (private / designed backbone)
                              │ ProteinStructure
                              ▼
  L0 leakage protocol ─► L1 shape→AA probs + calibration/abstention
                              │ SequenceProbabilities
              ┌───────────────┼────────────────┬─────────────────┐
              ▼               ▼                ▼                 ▼
        L2 binding      L3 mutation      L4 environment    L5 mRNA/omics
        ligand/pocket   stability/       Topt adapter      codon design,
        matching        function/binding (qualified null)  mistranslation
              └───────────────┼────────────────┴─────────────────┘
                              ▼
                    L6 macroscopic effect (aggregation × exposure, LoF)
                              ▼
              L7 interactive platform  +  DESIGN STUDIO (new proteins)
```

All arrows are connector messages (`connectors/`, schema v1.0.0):
`ProteinStructure, ResidueFeatures, SequenceProbabilities, BindingContext,
MutationEffect, EnvironmentContext, OmicsContext, MacroscopicEffect,
DesignedProtein` — each provenance-tagged
trained/measured/prototype/null/assumed/pending.

## Data sources

| Source | Use | Scale | Notes |
|---|---|---|---|
| AlphaFold DB | backbone by UniProt accession, pLDDT/PAE | 200M+ predicted structures in database | predictions, not experimental; derived from sequence |
| UniProt | search, accession, localization, mature-chain annotation | reviewed + unreviewed | signal peptide ≠ mature molecule |
| RCSB PDB | experimental structures, ligand complexes | ~200k entries | L2 complexes; pretraining leakage disclosed |
| Tsuboyama 2023 / FireProt | L3 stability training/external | 238,203 / 3,403 mutations | CC BY 4.0; opposite ΔΔG signs caught |
| ProteinGym / SKEMPI | L3 function / binding | 11,013 DMS / 2,540 binding singles | per-assay ρ only; grouped CV |
| HPA / Kazusa | L5 expression/localization, codon usage | 142 human proteins joined; 1.37M *E. coli* codons | coding sequence banned as input |
| ClinVar | L6 variant panels | 3,197 variants / 40 genes | not clinical |

## Training scale per layer (measured, Round 4 pending)

| Layer | Dataset actually used | Status | Headline |
|---|---|---|---|
| L1 calibration | 320 proteins, 60,536 residues | measured | top-1 35.0%, isotonic ECE 0.0028 |
| L1 own MLP/GNN | 705 proteins, 145,257 residues | trained | GNN 19.8% top-1 vs MLP 18.8% |
| L2 binding | 48 complexes, 587 interface residues | measured | 65.5% vs 49.0% off vs 62.0% shuffled |
| L3 stability | 238,203 mutations | trained | ρ 0.744 held-out, 0.629 external |
| L3 function/binding | 11,013 / 2,540 | trained | ρ 0.410 / 0.506 |
| L4 environment | 15 taxa, 683,034 residues | qualified null | interpolates, extrapolation fails |
| L5 omics/codon | 142 proteins; 3 host codon tables | prototype | joint null, expression clean null |
| L6 macro | 3,197 ClinVar variants | prototype | composite AUROC 0.755, not clinical |
| L7 platform | lysozyme seed live; multi-protein in progress | prototype | streamlit demo verified |
| Design studio | 20 lysozyme designs proof | prototype | 57.4% recovery, unvalidated |

Round 4 scale-up (thousands of proteins, 150–300 complexes, logit-level
L4, ProteinMPNN-level L5, held-out-gene L6) is **in progress**; numbers
enter this table only from completed reports.

## Honest status rules

1. **Trained** = parameters fitted + held-out test. Only L1-own and L3 heads qualify so far.
2. **Prototype** = working instrument, assumed/heuristic weights, labelled in UI.
3. **Null** = measured and did not survive honest validation (L4 extrapolation, L5 expression) — a result, not a failure to run.
4. No clinical claims. No designed protein is validated until refolded and experimentally tested.
5. Leakage bans are code, not advice: `connectors/models.py FORBIDDEN_LEAKAGE_FIELDS`, negative-control tests included.

## Mega files

One file per layer in `mega/` (L0–L7 + DESIGN_STUDIO): purpose,
inputs/outputs, dataset/licence, metrics/controls, micro-details
(units, sign conventions, thresholds), failure modes, explain-back questions.
