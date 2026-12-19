# Protein Inverse-Folding Platform — Streamlit

Shape in, amino acids out — for as many proteins as possible.

- **Library**: curated proteins (lysozyme, myoglobin, haemoglobins, GFP,
  albumin, TP53 domain, EGFR/BRAF kinase domains, spike RBD, GroEL, DnaK…)
  with AlphaFold structures, precomputed ProteinMPNN unconditional
  probabilities, molecular-surface meshes, and ProteinMPNN
  
- **Search any protein**: UniProt name search or accession → live AlphaFold
  DB fetch. Every AlphaFold protein is reachable; residue-range boxes load
  domains of large proteins (interactive cap 1,500 residues).
- **Upload PDB**: any experimental/predicted structure, chain selector.
  Live/uploaded proteins use Apon's own GNN (NumPy inference, 19.8% top-1
  held-out, labelled in-app) because ProteinMPNN needs PyTorch, which
  Streamlit Community Cloud cannot reliably run. Library = ProteinMPNN.
- **Dissect components view**: explode slider peels surface/middle/core
  layers apart radially (residues, atoms, or layers) while backbone,
  neighbour (<10 Å) and disulfide strings keep components connected;
  optional transparent surface ghost of the original shape.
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

Repo root = this folder (`app.py`, `protein_core.py`, `requirements.txt`,
`.streamlit/config.toml`, `assets/`). Streamlit Community Cloud main file
`app.py`. No secrets needed; UniProt/AlphaFold APIs are public.

Data: AlphaFold DB, UniProt, RCSB PDB, Tsuboyama et al. Nature 2023,
FireProtDB. Models: ProteinMPNN, LigandMPNN, Apon's geometric GNN.
