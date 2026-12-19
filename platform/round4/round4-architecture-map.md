# Round 4 architecture map — scale-up, mega files, connectors, design

User directive: layers trained on large data, separate mega file per layer,
connector files for micro details, all proteins, create new proteins.
Answer per layer below with numbers. Honest headline: **much larger than
Round 3 everywhere, still not "all proteins" and not ProteinMPNN-scale
training** — CPU VM, resumable pipelines that keep growing.

## Layer / sublayer table

| Layer | Dataset (Round 4) | vs before | Status | Headline result |
|---|---|---|---|---|
| L1 calibration + own GNN | 3,223 proteins, 657,942 residues (497,587 pLDDT≥70), 8 taxa | 10.1× proteins vs 320; 4.6× vs 705 | TRAINED (own GNN) / MEASURED (MPNN) | Scaled GNN 18.8% top-1 cluster-split untouched test (MLP 15.8%, old-config 17.4%, shuffled 4.7%); MPNN 43.5% kept, isotonic ECE 0.0050 |
| L2 binding | 200 complexes, 48,907 residues, 2,122 interface, 141 ligands | 4.2× complexes vs 48 | MEASURED | Interface 62.6% on / 47.2% off / 58.6% shuffled; paired +15.3pp [+13.2,+17.5], 164/200; retrieval AUROC 0.903 (deflated from 0.975 at n=48) |
| L3 stability | Tsuboyama 238k muts train/test + FireProt external | same data, weights now exported | TRAINED + EXPORTED | MLP ρ 0.744 held-out / 0.629 external; NumPy inference verified max Δ 6.9e-07 |
| L3 function | 13 ProteinGym assays, 50,959 singles | 5→13 assays, 4.6× singles | TRAINED | Mean ρ 0.431 LOAO (0.451 orig-5 with MLP-ΔΔG); 13/217 assays = 6% coverage |
| L3 binding | 96 SKEMPI complexes, 3,550 muts | 37→96 complexes | TRAINED | ρ 0.478 grouped CV (≥30 subset replicates 0.506; drop = harder composition) |
| L4 environment | 1,755 proteins, 373,184 residues, 15 taxa 8–100 °C, frozen MPNN logits | decisive test on strong base | MEASURED, qualified | LOSO ΔNLL −0.00400; Pyrococcus −0.0269; cold-end hurt at pooled λ; leave-thermophiles-out still fails (+0.00180) |
| L5 omics prior | 648 human proteins, 41,217 surface residues, pre-registered γ=0.5 | 4.6× vs 142 | MEASURED confirmatory | Localization Δlog-loss −0.00268 on ProteinMPNN, shuffled +0.00019; expression tiny provisional |
| L5 codon/mistranslation | 3-host designer + L3-weighted burden (Round 3) | unchanged | PROTOTYPE | Scoped honestly in L5_MEGA.md |
| L6 macro | 5,298 ClinVar variants, 78 genes, gene-held-out | 3,197/40 → 5,298/78 | TRAINED mixing | Learned full AUROC 0.844 [0.820,0.870] vs ΔΔG-alone 0.815; aggregation adds nothing; NOT clinical |
| L7 integration | all above via connectors | wiring specified | MEASURED components | L7_MEGA.md; Streamlit/GitHub = parent step |

## "Is it large data now?" — per layer
- L1: Yes for this project/VM (3,223 proteins, 658k residues); 0.56% of reviewed
  UniProt (576,073), 1.25% of reviewed 80–300 aa — not all proteins.
- L2: Adequately powered for the paired measurement (±2.2pp); 0.17% of
  filter-matching PDB entries — a measurement set, not a training corpus.
- L3: Stability genuinely large (238k mutations); function 6% of ProteinGym;
  binding 84.7% of SKEMPI unique singles at ≥10/complex.
- L4: 373k residues/15 taxa on the strong base; TEMPURA-scale path stated.
- L5: 648 human proteins pre-registered; reviewed human pool 9,706 not covered.
- L6: 5,298 variants = 2.7% of eligible ClinVar (caps stated); gene-held-out
  learned weights beat ΔΔG alone, aggregation term earns nothing.
- L7: Integration specified via connectors; public app update is parent's step.

## Mega files (separate file per layer)
- L1: layers/round4/L1_ownmodel/L1_MEGA.md (+ manifest.tsv, accessions_all.txt
  3,223, dataset_card.json, weights/, designs.fasta 456 records)
- L2: layers/round4/L2_binding/L2_MEGA.md (+ dataset_manifest.csv 200 rows,
  designs/designed_sequences.fasta 216 records)
- L3/L6: layers/round4/L3L6/L3_MEGA.md, L6_MEGA.md (+ export/stability_mlp_v2.*)
- L4/L5: layers/round4/L4L5/L4_MEGA.md, L5_MEGA.md (+ results/l*_offset_tables.json,
  PREREGISTRATION_L5.md, ProteinMPNN cache 2,423 proteins)
- L7: layers/round4/L7_integration/L7_MEGA.md

## Connector files (micro details)
layers/round4/connectors/: README_connector_index.md + specs/schemas for
L1 core, L1→L2, L1→L3, L2 binding, L3 mutation, L3→L6, L6 macro,
L4 environment, L5 mRNA/omics, L4/L5→L1. Units Å / kcal/mol (ΔΔG<0
stabilising) / °C; natural-log probabilities; leakage bans (coding sequence,
PTM keywords, neighbour identities, gene IDs); versioning; ablation contracts.

## Protein design / creation
Designed sequences sampled and saved (L1 456 records/24 backbones; L2 192
designs/24 pockets, interface recovery proxy 60.1% vs 42.6% context-off;
L3 saturation shortlist + 21 MPNN-distribution candidates scored; L4/L5
temperature/localization-conditioned composition shifts). All labelled
candidates/proxies — no refold, stability or experimental validation, no
validated new protein claimed. Own-GNN designs are novel-like-noise
(cross-perplexity 29.0 under ProteinMPNN), stated plainly.

## Reports
round4-L1-ownmodel-scale.md · round4-L2-binding-scale.md ·
round4-L3L6-scale.md · round4-L4L5-scale.md (each: dataset n, source/licence,
split, controls, delta vs previous, limitations, 3 explain-back questions)

## Remaining gaps
Family split is k-mer approximation (no MMseqs2); AlphaFold/MPNN pretraining
leakage disclosed not eliminated; L4 single-λ cold harm + no thermophile
extrapolation; L5 annotation circularity not excluded; L6 not clinical,
within-gene shuffle composition effect; designs unvalidated; Streamlit/GitHub
publishing of Round 4 numbers/artifacts still to do (parent).
