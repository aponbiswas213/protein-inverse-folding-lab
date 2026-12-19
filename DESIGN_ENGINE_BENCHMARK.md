# Design engine benchmark (Phase 5, 2026-12-19)

Reproduce: `cd streamlit_app && python3 benchmark_design_engine.py --n 40`
(seed 37). Library assets `assets/library/*.npz` keys:
`atom_res, atoms, ca, colors, faces, neigh, nums, plddt, probs,
residue_idx, verts` — `probs` is L×20 (ProteinMPNN unconditional), `ca` L×3,
`neigh` per-residue neighbour counts (burial).

Setup: 5 proteins (P00698 lysozyme L=129, P02144 myoglobin L=154,
P69905 haemoglobin α L=142, P42212 GFP L=238, P62979 ubiquitin L=76),
40 designs/protein/condition, every 17th position fixed, masked refinement
= 5 rounds, remask 25% mixed low-confidence/random, neighbour_weight=1.5.
All designs scored under the **original** probs + CA neighbour graph
(cutoff 10 Å, ≤12 neighbours, mean degree ≈11). Control: probs rows
position-shuffled before sampling, still scored on the original probs.

Aggregate = mean across the 5 proteins. Identity ± SD is within-protein
design-to-design SD, averaged. **These numbers measure agreement with the
input probs and the heuristic neighbour potential only — not folding
validity. No structure was predicted for any design.**

## T = 0.3 (app default)

| condition | mean logp | identity to WT | pairwise identity (diversity = 1−) | neighbour compat. | proxy | fixed compliance | runtime/design |
|---|---|---|---|---|---|---|---|
| independent | −1.007 | 0.555 ± 0.021 | 0.755 | −0.016 | 0.584 | 1.000 | ~3 ms |
| masked refinement | **−0.972** | 0.564 ± 0.019 | 0.828 | **−0.011** | 0.590 | 1.000 | ~10 ms |
| independent, shuffled probs | −3.856 | 0.118 ± 0.010 | 0.753 | −0.032 | 0.266 | 1.000 | ~3 ms |
| masked refinement, shuffled probs | −3.852 | 0.119 ± 0.008 | 0.823 | −0.024 | 0.269 | 1.000 | ~11 ms |

## T = 1.0

| condition | mean logp | identity to WT | pairwise identity | neighbour compat. | proxy | fixed compliance | runtime/design |
|---|---|---|---|---|---|---|---|
| independent | −1.760 | 0.421 ± 0.032 | 0.378 | −0.012 | 0.469 | 1.000 | ~4 ms |
| masked refinement | **−1.280** | 0.494 ± 0.030 | 0.541 | **−0.002** | 0.546 | 1.000 | ~10 ms |
| independent, shuffled probs | −3.879 | 0.115 ± 0.015 | 0.380 | −0.021 | 0.270 | 1.000 | ~3 ms |
| masked refinement, shuffled probs | −3.851 | 0.119 ± 0.014 | 0.535 | −0.012 | 0.273 | 1.000 | ~11 ms |

## Reading the numbers honestly

- Refinement helps most where independent sampling is weakest: at T=1.0
  mean logp improves by +0.48 and neighbour compatibility by +0.011; at the
  conservative T=0.3 the gain is small (+0.035 logp, +0.005 compat.) because
  independent samples are already near the probs' modes. Per-protein gains
  were consistent in sign at both temperatures (all 5 proteins, both
  metrics).
- **Diversity cost:** refinement converges designs toward shared modes —
  pairwise identity rises 0.755→0.828 (T=0.3) and 0.378→0.541 (T=1.0).
  `diversity_weight` buys it back at a logp price (T=1.0, no fixed
  positions, same 5 proteins): weight 0/1/2/4 → pairwise identity
  0.508/0.416/0.346/0.237, mean logp −1.276/−1.445/−1.618/−1.997.
  Suggested UI default: diversity_weight ≈ 1 when generating a panel.
- **Shuffled-probs control behaves as it should:** identity collapses to
  ~0.12 and mean logp to ~−3.85 for both samplers, so the refinement gain
  is signal from the real probs/graph, not the sampler gaming its own
  score. (Neighbour compatibility stays slightly higher under refinement
  even when shuffled — expected, since that term is partly
  sequence-chemistry-only; it is the weakest, most heuristic metric here.)
- Fixed-position compliance was exactly 1.000 in every condition
  (5 proteins × 40 designs × 2 temperatures × 4 conditions).
- Runtime is trivial (~10 ms/design at these lengths, pure NumPy), so the
  app can offer e.g. 50 designs × 8 rounds interactively.
