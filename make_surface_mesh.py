"""Generate molecular surface mesh (SDF + marching cubes) from lysozyme PDB.
Run with lab venv (needs scikit-image, scipy, numpy):
  ../.venv/bin/python make_surface_mesh.py
Output: assets/lysozyme_surface.npz (verts, faces, colors, residue_idx)
"""
import json, os
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
COLORS = {"core": (36, 86, 214), "mid": (10, 166, 166),
          "surf": (245, 130, 11), "cat": (224, 35, 24)}
SPACING = 0.55  # Angstrom per voxel
PAD = 4.0

residues = json.load(open(os.path.join(ASSETS, "lysozyme_residues.json")))
atoms, radii, res_idx = [], [], []
for line in open(os.path.join(ASSETS, "lysozyme_mature.pdb")):
    if not line.startswith("ATOM"):
        continue
    el = line[76:78].strip() or line[12:16].strip()[0]
    if el == "H":
        continue
    atoms.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    radii.append(VDW.get(el, 1.6))
    res_idx.append(int(line[22:26]) - 19)
atoms = np.array(atoms); radii = np.array(radii); res_idx = np.array(res_idx)

lo = atoms.min(0) - PAD
hi = atoms.max(0) + PAD
shape = np.ceil((hi - lo) / SPACING).astype(int) + 1
grid = np.stack(np.meshgrid(*[lo[i] + SPACING * np.arange(shape[i]) for i in range(3)],
                            indexing="ij"), -1).reshape(-1, 3)
# SDF: min over atoms of (distance - vdW radius); chunked KDTree nearest few
tree = cKDTree(atoms)
dists, idxs = tree.query(grid, k=8)
sdf = (dists - radii[idxs]).min(1).reshape(shape)
sdf = gaussian_filter(sdf, sigma=0.9)  # smooth molecular surface

verts, faces, normals, _ = marching_cubes(sdf, level=0.0, spacing=(SPACING,) * 3)
verts = verts + lo
# Vertex colour from nearest atom's residue burial class
_, nearest = tree.query(verts, k=1)
v_res = res_idx[nearest]
colors = np.zeros((len(verts), 3), dtype=np.uint8)
for i, r in enumerate(v_res):
    if r in (34, 51):
        c = COLORS["cat"]
    else:
        n = residues[r]["neighbors10"]
        # Surface-area calibrated thresholds (mesh vertices sample area, not atoms):
        # >=21 core, >=15 middle, else surface — keeps orange surface wrap visible.
        c = COLORS["core"] if n >= 21 else COLORS["mid"] if n >= 15 else COLORS["surf"]
    colors[i] = c

out = os.path.join(ASSETS, "lysozyme_surface.npz")
np.savez_compressed(out, verts=verts.astype(np.float32), faces=faces.astype(np.int32),
                    colors=colors, residue_idx=v_res.astype(np.int16))
print(f"atoms={len(atoms)} grid={shape} verts={len(verts)} faces={len(faces)}")
print("bounds min", verts.min(0).round(2), "max", verts.max(0).round(2),
      "extent", (verts.max(0) - verts.min(0)).round(2))
print(out, os.path.getsize(out), "bytes")
