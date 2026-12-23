# Protein Inverse-Folding Platform — Streamlit

Shape in, amino acids out — for as many proteins as possible.

- **Library**: curated proteins (lysozyme, myoglobin, haemoglobins, GFP,
  albumin, TP53 domain, EGFR/BRAF kinase domains, spike RBD, GroEL, DnaK…)
  with AlphaFold structures, precomputed ProteinMPNN unconditional
  probabilities, molecular-surface meshes, and ProteinMPNN
  
- **Search UniProt**: name / gene / organism fields → candidate list you
  disambiguate yourself (nothing auto-selected) → AlphaFold DB fetch of the
  chosen accession. Residue-range boxes load domains of large proteins
  (interactive cap 1,500 residues).
- **Direct ID**: UniProt accession (sequence record + stats, then optional
  AlphaFold fetch), PDB ID (experimental RCSB structure, B-factor labelled,
  ligands preserved for the pocket view), or AlphaFold accession (pLDDT
  labelled).
- **Upload**: structure `.pdb/.ent/.cif/.mmcif` or sequence
  `.fasta/.fa/.faa/.txt` via `protein_core.load_input_bytes` (25 MB limit,
  validation errors shown, warnings/quality report displayed, chain
  selector). FASTA shows a sequence record; an AlphaFold lookup is offered
  only when the header carries a UniProt accession.
- **Paste sequence / FASTA**: validated sequence record with composition
  stats. Arbitrary sequences are **not** folded here — no structure is
  predicted from sequence alone.
- Live/uploaded structures use Apon's own GNN v4 (NumPy inference, 28.6% top-1 / 67.5% top-5 cluster-held-out,
  held-out, `probs_source=own_gnn`) because ProteinMPNN needs PyTorch,
  which Streamlit Community Cloud cannot reliably run. Library =
  ProteinMPNN (`probs_source=proteinmpnn`). Every load shows structural
  quality, warnings, provenance and evidence labels.
- **Dissect components view**: explode slider peels surface/middle/core
  layers apart radially (residues, atoms, or layers) while backbone,
  neighbour (<10 Å) and disulfide strings keep components connected.
  The original shape stays clearly visible: a higher-contrast translucent
  surface ghost (opacity 0.30) outlined by **dark navy real-shape edges** —
  a decimated mesh wireframe plus crease/feature edges (dihedral-angle
  threshold) — with an edge toggle and edge-strength slider (denser,
  thicker, darker outline). A static trace cannot be a true view-dependent
  silhouette, so the edges trace the mesh's actual geometry.
- **Representations**: surface, cartoon-ish ribbon (Cα spline tube, width
  and colour by approximate secondary structure), backbone (N–Cα–C when
  atom names are loaded, else Cα spline), ball-and-stick for the selected
  residue's neighbourhood (distance-inferred bonds), ligand/pocket
  (HETATM ligands + ≤5 Å pocket residues; graceful "unavailable" message
  for AlphaFold/library structures, which carry no ligands), residue
  network, and dissection.
- **Colouring modes** (apply across representations): burial
  core/middle/surface, secondary structure (approximate Cα-geometry
  heuristic — helix = tight i→i+3, strand = extended + non-local partner;
  **not DSSP**, boundaries ±1–2 residues), chain (uniform while a single
  chain is loaded; activates with per-residue chain data), amino-acid
  category, AlphaFold pLDDT vs B-factor (labelled by the record's
  `confidence_source` — pLDDT only for AlphaFold, B-factor for RCSB
  experimental, "source unknown" for uploads), SASA/burial proxy
  (neighbour-count exposure, not a computed SASA), interface/pocket,
  match/mismatch, and model confidence.
- **Sequence viewer**: blocks of 10 / rows of 50 with the selected residue
  highlighted; slider, residue picker, prev/next and search
  (`53`, `E53`, `Glu53`, `Glu`) all share Streamlit session state and move
  the 3D highlight with them. Clicking a sequence letter is not wired
  back (no click callback in this Plotly/Streamlit setup).
- **Prediction provenance cards**: inverse-folding probabilities, ΔΔG and
  design scores each carry model/version, training data, benchmark,
  confidence, out-of-distribution notes and limitations, with evidence
  colours (green verified / blue model / yellow heuristic / grey
  unavailable). **ΔΔG guard**: the L3 head was trained on ProteinMPNN
  log-odds, so for live/uploaded proteins (own-GNN probabilities) ΔΔG is
  withheld everywhere (mutation explorer, design tables, variant builder)
  with a source-mismatch warning instead of an unvalidated number. All
  ΔΔG goes through the single checked core path
  (`predict_ddg_checked` / `additive_ddg_checked` with the probs_source
  tag); the app has no duplicate ΔΔG formula.
- **Download structure**: original file for uploads; clearly labelled
  reconstructed PDB (selected chain/range, ligands as HETATM) for
  fetched AlphaFold/RCSB records; library assets store
  coordinates/mesh/probabilities but not PDB text or atom names, so
  library downloads are FASTA plus an explanation.

### PyMOL / PyMOLish Studio companion export (.pml)

The **⬇ PyMOL / PyMOLish script (.pml)** button next to the structure/FASTA
downloads generates a small PyMOL command script (`pymol_export.py`,
original code) that opens the structure you are viewing with the lab's
burial colouring — blue core (≥18 neighbours), teal middle, orange surface
(<12) — as cartoon + transparent surface on white, with named
`core_residues` / `mid_residues` / `surface_residues` selections, the
currently selected residue highlighted as red sticks with a label, and
ray-trace-ready settings for publication figures. Put the downloaded
structure file next to the `.pml`, then run `pymol file.pml` or open it in
[PyMOLish Studio](https://github.com/adrian-jasinski/pymolish-studio)
(Adrian Jasinski's desktop fork of open-source PyMOL; browser demo at
https://adrian-jasinski.github.io/pymolish-wasm/), which inspired this
companion export. Honest scope: this is a figure/companion export only —
no PyMOLish code was copied and the fork is **not** embedded in the lab
(it is a desktop/WASM application, not something Streamlit can host);
the lab's own viewer remains Plotly. For library proteins, whose PDB text
is not stored, load the same accession via Direct ID and download its
structure first, as the script header explains.

### 3Dmol.js embed — evaluated, not adopted (yet)

Feasible: `st.components.v1.html` can load 3Dmol.js from a CDN, embed the
PDB text, and render cartoon/surface/stick with click callbacks *inside*
the iframe. Blockers for this app: (1) click/selection sync back into
Streamlit state needs a custom component (`declare_component` with a
frontend build) — `components.html` is one-way, so the sequence viewer,
mutation explorer and dissection could not follow a 3Dmol click;
(2) CDN dependence (offline/Community-Cloud reliability, version drift);
(3) the dissection view (explode + strings + ghost edges) and provenance
colouring are custom Plotly traces 3Dmol cannot reproduce. Plotly stays
the renderer; revisit 3Dmol only as an optional read-only cartoon if a
custom component is ever built for two-way selection sync.
- **Design studio**: sample new sequences for a backbone (temperature,
  fixed residues, seed), score identity/mean log-probability/approx.
  additive ΔΔG, multi-mutation variant builder, FASTA download. Designed
  sequences are computational candidates needing folding validation.
- Mutation explorer wired to the trained L3 stability head; L1–L7 measured
  results with honest trained/prototype/null labels.

## Run locally

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

## Rebuild library assets

```bash
../.venv/bin/python build_library.py   # AlphaFold + ProteinMPNN + meshes
```

## Deploy

Repo root = this folder (`app.py`, `protein_core.py`, `protein_input.py`,
`records.py`, `requirements.txt`, `.streamlit/config.toml`, `assets/`).
Streamlit Community Cloud main file `app.py`. No secrets needed;
UniProt/AlphaFold/RCSB APIs are public.

Data: AlphaFold DB, UniProt, RCSB PDB, Tsuboyama et al. Nature 2023,
FireProtDB. Models: ProteinMPNN, LigandMPNN, Apon's geometric GNN.
