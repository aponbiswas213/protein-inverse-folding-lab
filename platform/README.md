# Protein inverse-folding platform — mega files & connectors

Part of Apon Biswas's seven-layer context-aware protein inverse-folding
megaproject. Live demo: https://protein-inverse-folding-lab.streamlit.app/
Repo: https://github.com/aponbiswas213/protein-inverse-folding-lab

## Layout (for GitHub publication — upload `platform/` as-is)

```
platform/
  MEGA_ARCHITECTURE.md      whole system: L0-L7 + design studio, data sources, scale table
  mega/                     one mega file per layer
    L0_prior_work_and_leakage_protocol.md
    L1_shape_to_amino_acids.md
    L2_binding_and_pocket_matching.md
    L3_mutation_knobs.md
    L4_environment_adapter.md
    L5_mrna_omics_mistranslation.md
    L6_macroscopic_effect.md
    L7_integrated_platform.md
    DESIGN_STUDIO_create_new_proteins.md
  connectors/               machine-readable inter-layer contracts (schema v1.0.0)
    models.py               dataclasses + validators + leakage ban list
    examples.py             example payloads (lysozyme P00698)
    make_schemas.py         regenerate JSON Schemas + example JSON
    schemas/*.schema.json   JSON Schema per message type
    examples/*.json         validated example payloads
    tests/test_connectors.py  positive + negative-control tests
```

## Connector rules

- Every message: `schema_version`, `message_type`, `protein_id`, `provenance`
  (source + status trained/measured/prototype/null/assumed/pending).
- Units frozen: angstrom, °C, kcal/mol; ΔΔG < 0 stabilising;
  burial = Cα neighbours <10 Å; interface = within 5 Å of ligand.
- Leakage fields (coding DNA/mRNA, native codons, PTM sites, neighbour
  identities, gene-ID-as-feature) are rejected by validators and schemas.
- Versioning: semver. Breaking field change = major bump + migration note;
  validators reject unknown versions instead of silently accepting.

## Run tests

```bash
cd platform
python -m connectors.make_schemas
python -m connectors.tests.test_connectors
```

Claims trace to stage/round reports in the goal workspace; Round 4
scale-up numbers are marked pending until those reports complete.
