# Data Sources, Versions & Licences

Snapshot 2026-12-19. Licence column records only what is stated **in the
repo**; "not recorded" means the audit found no licence note in-tree and it
must be verified before redistribution — not that use is unlicensed.

| Source | Used for | Version / access | Licence (in-repo record) |
|---|---|---|---|
| AlphaFold DB (EBI) | Backbones + pLDDT: training (705), L1 (320), L4 (1,895), library (37), live fetch | API `alphafold.ebi.ac.uk/api/prediction/<acc>`; model version not pinned in code (`pred[0]`, pdbUrl) | Not recorded in repo — verify AF DB terms (CC BY 4.0 for DB content) before redistributing assets |
| UniProt REST | Reviewed protein pools, search, localization CC/keywords (L5), canonical sequences (L6) | `rest.uniprot.org`, fields whitelisted in L5 fetch | CC BY 4.0 (stated in `layers/L5_mrna_omics/round2/fetch_and_rerank.py:30`) |
| RCSB PDB | L2 48 ligand complexes, stage-2 pilot 14 | PDB files cached in `layers/round3/L2/pdbs/`, `dataset/stage2_pdbs/` | Not recorded in repo |
| Tsuboyama et al. mega-scale stability | L3 ΔΔG train/test (238,203 mutations) | Zenodo 7992926, v2_230420; `dG_site_feature_Fig3.csv` + AlphaFold model PDBs zip (md5s in L3 metrics) | CC BY 4.0 (`layers/L3_mutation/README.md`) |
| FireProtDB | L3 external test (3,403 mutations, 99 proteins) | Zenodo 8169289, v1.0.0, `4_fireprotDB_bestpH.csv` | CC BY 4.0 (same README) |
| ProteinGym DMS | L3b function head (5 assays, LOAO) | v1.3 substitutions zip in `layers/L3_mutation/data_raw_l3b/` | MIT (stated in `README_L3B.md`) |
| SKEMPI 2.0 | L3b binding head (≥30 singles/complex) | `skempi_v2.csv` | Paper CC BY 4.0; **no explicit data licence stated** (README_L3B) — verify before redistribution |
| ClinVar | L6 panels (3,197 + 325 variants) | NCBI FTP `variant_summary.txt.gz`, ~460 MB, mtime 2026-12-19 in run log | Not recorded in repo |
| Kazusa codon usage | L5 codon designer (E. coli W3110, yeast, human) | kazusa.or.jp tables, retrieved 2026-12-19; header-sum validated | Not recorded in repo |
| Human Protein Atlas | L5.3 expression/localization join (142 proteins) | proteinatlas.org TSV zips (RNA tissue consensus, subcellular location) | CC BY 4.0 for HPA content; consensus RNA includes GTEx-derived data (stated in fetch script) |
| Ensembl REST | ENST→ENSG mapping (join key only) | `rest.ensembl.org/lookup/id` | Not recorded in repo |
| Literature Topt values | L4 15 taxa (8–100 °C) | Per-taxon citations in `layers/round3/L4L5/results_l41.json` | Facts with citations; human 37 °C = body temp, flagged |

## Models (vendored / pretrained)
| Model | Weights used | Licence |
|---|---|---|
| ProteinMPNN (Dauparas) | vanilla v_48_020 (library probs, L3 features); other v_48_* present unused | MIT (`ProteinMPNN/LICENSE`, ©2022) |
| LigandMPNN (Dauparas) | ligandmpnn_v_32_020_25 (L2) | MIT (`LigandMPNN/LICENSE`, ©2024) |
| Own MLP / direction-MLP / GNN | `training/model.pt`, `training/gnn/*_model.pt`, exported `streamlit_app/assets/gnn_weights.npz` | Project's own; **no root LICENSE in repo — add one** |
| L3 ridge-18 ΔΔG head | `stability_head.json` (plain coefficients) | Project's own; trained on CC BY 4.0 data above |

## Derived data shipped in repo
Library npz assets (coords, probs, meshes — derived from AlphaFold +
ProteinMPNN), training caches (`training/data/<acc>/`), L3 MPNN cache,
round-3 residues CSVs, rich-feature cache (`round3/L3/results/
rich_dataset.npz`, 134 MB). Redistribution of derived assets inherits
upstream terms — the AF DB / PDB / ClinVar / Kazusa licence notes above
should be closed out in Phase 7 before public release packaging.

## Provenance artifacts
`training/provenance.csv` (705 proteins), `layers/round3/L1/accessions.tsv`
+ `selection_meta.json` + pool files, `layers/L4_environment/data_round2/
provenance_round2.csv`, L3 source-zip md5s in metrics, L6 pre-registrations,
connector `provenance` field requirement (source + trained/measured/
prototype/null/assumed/pending status per message).
