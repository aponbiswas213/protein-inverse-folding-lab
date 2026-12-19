# Connector index — Round 4 micro-detail interfaces

Every layer interface is specified as a connector file (human-readable spec) plus,
where feasible, a machine-readable JSON schema. Conventions that hold across all
connectors: coordinates in Ångström; ΔΔG in kcal/mol with **ΔΔG < 0 = stabilising**;
temperature in °C (Topt, with provenance); probabilities are natural-log unless a
connector says otherwise; coding DNA/mRNA sequence, native codons, PTM-site identity,
neighbour amino-acid identities and gene IDs are **leakage** and never features;
each connector is versioned (e.g. `l2-binding/1.0`) and states its ablation contract
(the control that must collapse if the interface is shuffled).

| Connector | From → To | Spec | Schema |
|---|---|---|---|
| L1 core record | structure → L1 | connector_L1_core.md | connector_L1_core.schema.json |
| L1 → L2 | per-residue probs/burial → binding | connector_L1_to_L2.md | connector_L1_to_L2.schema.json |
| L1 → L3 | log-odds/burial → mutation heads | connector_L1_to_L3.md | connector_L1_to_L3.schema.json |
| L2 binding | ligand atoms/pocket → interface scores | connector_L2_binding.md | connector_L2_binding.schema.json |
| L3 mutation | wt/mut + features → ΔΔG/function/binding | connector_L3_mutation.md | l3_mutation_record.schema.json |
| L3 → L6 | ΔΔG + exposure → macro score | connector_L3_to_L6.md | (see L6 schema) |
| L6 macro | variant record → pathogenicity score (not clinical) | connector_L6_macro.md | l6_macro_record.schema.json |
| L4 environment | Topt + burial → logit offsets | connector_L4_environment.md | (JSON in spec) |
| L5 mRNA/omics | localization/expression → prior offsets | connector_L5_mrna_omics.md | (JSON in spec) |
| L4/L5 → L1 | offsets applied to frozen ProteinMPNN log-probs | connector_L4L5_to_L1.md | (JSON in spec) |
| L7 integration | all layers → interactive instrument | ../L7_integration/L7_MEGA.md | — |

Exported artifacts that implement these connectors:
- L1 GNN weights: `layers/round4/L1_ownmodel/weights/`
- L3 stability MLP v2: `layers/round4/L3L6/export/stability_mlp_v2.{npz,json}` +
  pure-NumPy `stability_mlp_v2_inference.py` (verified vs PyTorch, max |Δ| 6.9e-07)
- L4/L5 offset tables: `layers/round4/L4L5/results/l4_offset_tables.json`,
  `l5_offset_tables.json` (all-data fits = design exploration only; LOSO/CV numbers
  are the honest claims)
- Designed sequences: `L1_ownmodel/designs.fasta`,
  `L2_binding/designs/designed_sequences.fasta` (candidates, not validated proteins)
