# Architecture

Snapshot 2026-12-19 (round-4 in progress elsewhere, not included).

## System map

```
INPUT PATHWAYS (streamlit_app/app.py)
  ├─ Library (37 proteins) ── assets/library/*.npz + index.json
  │     AlphaFold structure (trimmed) + ProteinMPNN unconditional probs
  │     + precomputed marching-cubes mesh        [offline: build_library.py]
  ├─ Search any protein ───── UniProt REST search → AlphaFold DB fetch
  │     (protein_core.search_uniprot / fetch_alphafold)
  └─ Upload PDB ───────────── chain selector + residue-range trim, ≤1500 aa
        │
        ▼  live/upload only: own GNN NumPy inference (protein_core.gnn_probs,
           assets/gnn_weights.npz) — no PyTorch at runtime
CORE (streamlit_app/protein_core.py)
  parse_pdb_text → features25 → build_graph(k=20) → GNN probs L×20
  surface_mesh (SDF + marching cubes; sphere-union fallback)
  sample_designs (independent per-position) + design_scores
APP SURFACES (app.py)
  Molecular surface │ Residue network │ Dissect/explode + strings
  Mutation explorer (L3 ridge-18 ΔΔG head, assets/stability_head.json)
  Design studio (temperature/fixed/seed, variant builder, FASTA export)
  Seven-layer measured-results cards (hard-coded summaries + figures)
OFFLINE RESEARCH (layers/, training/, dataset/)
  L1 calibration · L2 binding · L3 mutation · L4 environment ·
  L5 mRNA/omics · L6 macroscopic · own MLP/GNN training
  Vendored: ProteinMPNN/ + LigandMPNN/ (MIT) for offline probs/designs
CONTRACTS (platform/connectors/, schema v1.0.0)
  9 message types, dataclasses + JSON Schema + leakage validators
  NOTE: schemas only — the app does not call the connectors at runtime.
```

## Components

### streamlit_app/ (deployed instrument, L7)
- `app.py` (861 lines): UI, three input pathways, Plotly 3D views
  (surface/network/dissect), mutation explorer, design studio, layer cards.
  Forced light theme CSS. Caching via `st.cache_data` on library load,
  UniProt search, AlphaFold fetch, structure processing.
- `protein_core.py` (257 lines): PDB parser, 25 backbone-geometry features
  (must match `training/train_model.py`), kNN graph + 27 edge features
  (local frames, direction, pair distances, alignment, separation),
  NumPy GNN forward pass (encoder → 2 message layers → head, GELU/LayerNorm),
  surface meshing, AlphaFold/UniProt clients, design sampling/scoring.
- `build_library.py` (209 lines): offline asset builder — AlphaFold fetch,
  trim to mature/domain range, ProteinMPNN unconditional probs (subprocess),
  mesh, optional autoregressive designs (`SAMPLE_DESIGNS=1`, currently not
  shipped: all `designs` empty). Cache in `/tmp/protein_library_cache`.
- `assets/`: `library/` 37 npz + index, `gnn_weights.npz` (102 KB),
  `stability_head.json`, `results.json` (legacy lysozyme), figures,
  lysozyme Blender renders/turntable.
- `requirements.txt`: streamlit≥1.37, plotly≥5.22, numpy, pandas, scipy,
  scikit-image (unpinned above lower bounds).

### training/ (own models)
- `download_data.py` → `data/<acc>/` (model.pdb, plddt.json, meta.json,
  features.npz; 708 dirs incl. smoke tests), `provenance.csv` (705 proteins).
- `train_model.py`: geometric MLP 25→192→192→20 → `model.pt`, `results.json`
  (18.8% top-1). `gnn/train_gnn.py`: message-passing GNN (hidden 48, 2
  layers, k=20, 26,180 params) → `gnn/full_model.pt` (19.8%);
  `gnn/train_direction_mlp.py`: direction-feature MLP (19.7%). Ablation
  modes (no_direction/no_message/shuffled) each with results/log/weights.
  Graph cache in `/tmp/gnn_graph_cache_k20.npz` (rebuildable, not in repo).

### layers/ (research, ~3.8 GB incl. raw data/caches)
- `L3_mutation/` round-1 ΔΔG ridge + L3b function/binding heads, raw zips,
  MPNN cache, `stability_head.json` export.
- `L4_environment/`, `L5_mrna_omics/`, `L6_macroscopic/`: round-1/2 scripts,
  results JSON/CSV, figures, pre-registrations (L6).
- `round3/{L1,L2,L3,L4L5,L6}/`: scaled sublayer studies with READMEs,
  results, logs. `round4/`: in progress, out of audit scope.
- `dataset/` (lab root): stage-1/2 pilot structures, residues CSVs,
  summaries — superseded by round-3 where overlapping.

### platform/ (contracts + mega docs)
- `connectors/models.py` (335 lines): dataclasses, validators, leakage
  ban-list; `schemas/*.schema.json` (9), `examples/` (lysozyme payloads),
  `tests/test_connectors.py` (only test file in project).
- `mega/L0–L7 + DESIGN_STUDIO` markdown: per-layer design docs;
  `MEGA_ARCHITECTURE.md` overview. Claims trace to goal-workspace reports.

### Vendored
- `ProteinMPNN/` (180 MB, MIT ©2022 Dauparas): vanilla/soluble/CA weights
  v_48_002/010/020/030; used weight: vanilla v_48_020.
- `LigandMPNN/` (34 MB, MIT ©2024): ligandmpnn_v_32_020_25 +
  proteinmpnn_v_48_020; used for L2 ligand/noligand/shuffled conditions.
- `blender3d/` (48 MB): lysozyme renders. Root scripts (`stage*.py`,
  `build_widget*.py`, `interactive*.html`): early prototypes, superseded.

## Data flow & invariants
- Alphabet order `ACDEFGHIKLMNPQRSTVWY` everywhere (ProteinMPNN +X dropped,
  probs renormalised over 20 in `build_library.py`).
- Burial = Cα neighbours <10 Å excluding |i−j|≤1 (parser, L3, L6 agree;
  colour thresholds differ — see KNOWN_LIMITATIONS B7).
- ΔΔG sign: negative = stabilising (charter convention; Tsuboyama source
  flipped, FireProt as-is — verified in L3 code/README).
- Units: Å, °C, kcal/mol (connector contract).
- Leakage ban: no coding DNA/mRNA, native codons, neighbour identities,
  gene-ID-as-feature in any layer input (connector validators enforce for
  messages; layer code follows by construction).

## Known architectural seams
1. Two probability sources (ProteinMPNN library vs own-GNN live) behind one
   `P["probs"]` interface — downstream ΔΔG/design code cannot tell them
   apart (bug B1). Provenance is a display string (`P["source"]`), not data.
2. Connectors not wired into runtime; layer integration is via files.
3. Round-3 MLP-rich ΔΔG (ρ=0.744) not deployed; app ships ridge-18 (0.700).
4. No backend/service split: Streamlit process does parsing, meshing
   (O(L²) + grid SDF) and inference inline; 1,500-residue cap is the guard.
