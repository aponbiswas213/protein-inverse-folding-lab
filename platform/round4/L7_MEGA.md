# L7 MEGA — Integrated interactive instrument (Round 4)

Status: MEASURED components, integration wiring specified; Streamlit/GitHub
publishing is the parent agent's step (this round did not edit `streamlit_app`).

## What L7 must show (per layer, with Round 4 numbers)
- L1: 3,223 proteins / 657,942 residues; own scaled GNN 18.8% top-1 cluster-split
  untouched test; ProteinMPNN kept-residue 43.5%, isotonic ECE 0.0050.
- L2: 200 complexes; interface 62.6% ligand-on vs 47.2% off vs 58.6% shuffled;
  paired +15.3pp [+13.2,+17.5]; retrieval combined AUROC 0.903.
- L3: stability MLP v2 ρ 0.744/0.629 exported for app inference; function mean
  ρ 0.431 (13 assays, 50,959 singles); binding ρ 0.478 (96 complexes).
- L4: temperature offsets on frozen ProteinMPNN, LOSO ΔNLL −0.00400;
  leave-thermophiles-out still fails; cold-end harm at pooled λ disclosed.
- L5: localization prior on ProteinMPNN confirmatory pre-registered
  Δlog-loss −0.00268 (648 human proteins); expression tiny/provisional.
- L6: learned mixing, gene-held-out AUROC 0.844; aggregation adds nothing;
  NOT clinical.

## Wiring contract
All inter-layer data flows follow `layers/round4/connectors/` (see
README_connector_index.md): units Å / kcal/mol (ΔΔG<0 stabilising) / °C,
natural-log probabilities, leakage bans, versioned schemas, ablation contracts.
App-ready artifacts: L3 `export/stability_mlp_v2.*` + NumPy inference;
L4/L5 `results/l*_offset_tables.json` (design-exploration fits labelled);
L1 `weights/`; designed-sequence FASTAs labelled candidates, not validated.

## Honest limits L7 must display
Not "all proteins" (L1 = 0.56% of reviewed UniProt); AlphaFold-from-sequence and
ProteinMPNN/LigandMPNN PDB-pretraining leakage disclosed, not eliminated;
cluster split is k-mer approximation; designs are proxies without refold or
experiment; L6 not clinical; L4 cannot extrapolate to unseen thermophily.
