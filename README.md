# Seven-Layer Protein Inverse-Folding Lab — Streamlit demo

Shape in, amino acids out. Interactive demo of Apon Biswas's 7-layer protein
inverse-folding megaproject: Blender space-filling renders + turntable,
interactive Plotly atom shape and residue-network views, mutation explorer,
and measured results for layers L1–L7 with honest trained/prototype/null labels.

## Run locally

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py            # http://localhost:8501
```

The app is self-contained: everything it needs is in `assets/`
(Blender renders, turntable video, lysozyme PDB, residue probabilities,
layer figures, and the trained L3 stability-head coefficients
`assets/stability_head.json` used by the mutation explorer; ~5 MB total).

## Deploy publicly on Streamlit Community Cloud (free)

Not yet deployed — this needs Apon's own accounts, in this order:

1. **GitHub**: create a public repo (e.g. `protein-inverse-folding-lab`) and
   push this `streamlit_app/` folder to it (app.py, requirements.txt, assets/).
2. **Streamlit Community Cloud**: sign in at https://share.streamlit.io with
   that GitHub account, click **New app**, pick the repo/branch, set the main
   file path to `streamlit_app/app.py` (or `app.py` if the folder is the repo root).
3. Deploy. You get a public URL like
   `https://protein-inverse-folding-lab.streamlit.app` that anyone can open.
   Every later `git push` redeploys automatically.

Notes: Community Cloud free tier sleeps after inactivity and wakes on visit.
No secrets/API keys are needed — all data is bundled in `assets/`.

## Data & models

AlphaFold DB (AF-P00698-F1 lysozyme), UniProt, RCSB PDB complexes,
Tsuboyama et al. mega-scale stability (Nature 2023, CC BY 4.0), FireProtDB.
ProteinMPNN + LigandMPNN (MIT) for inverse folding; Apon's own geometric
models (geometric MLP 18.8% top-1, message-passing GNN 19.8% top-1
held-out) trained on 705 AlphaFold proteins. Layer cards show Round 2/3
results with trained/measured/prototype/null labels. AlphaFold structures are
predictions; nothing here is a clinical predictor.
