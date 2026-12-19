#!/usr/bin/env python3
"""Build multi-protein library assets for Streamlit platform.
Fetch AlphaFold, trim mature/domain ranges, ProteinMPNN unconditional probs,
molecular surface mesh per protein. Resumable cache in /tmp/protein_library_cache.
Run: ../.venv/bin/python build_library.py
"""
import json, math, os, subprocess, sys, urllib.request
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.dirname(HERE)
ASSETS = os.path.join(HERE, "assets", "library")
CACHE = "/tmp/protein_library_cache"
os.makedirs(ASSETS, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
AA = "ACDEFGHIKLMNPQRSTVWY"
AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'}
VDW = {"C":1.70,"N":1.55,"O":1.52,"S":1.80,"SE":1.90}
COLORS = {"core":(36,86,214),"mid":(10,166,166),"surf":(245,130,11),"cat":(224,35,24)}

# accession, display name, organism, trim start, trim end (UniProt numbering, None=full), note, catalytic UniProt positions
LIBRARY = [
 ("P00698","Lysozyme C","Chicken",19,147,"Mature chain (signal peptide removed); catalytic Glu53/Asp70 in UniProt numbering",[53,70]),
 ("P02144","Myoglobin","Human",1,154,"Oxygen-storage globin",[]),
 ("P69905","Haemoglobin alpha","Human",1,142,"Alpha chain of haemoglobin tetramer",[]),
 ("P68871","Haemoglobin beta","Human",1,147,"Beta chain; sickle-cell Glu7Val in mature numbering",[]),
 ("P42212","Green fluorescent protein (GFP)","Jellyfish",1,238,"Beta-barrel fluorophore protein",[]),
 ("P00918","Carbonic anhydrase 2","Human",1,260,"Zn enzyme, CO2 hydration",[]),
 ("P00374","Dihydrofolate reductase (DHFR)","Human",1,187,"Folate pathway enzyme",[]),
 ("P61823","Ribonuclease A","Bovine",27,150,"Mature chain (signal peptide removed)",[]),
 ("P99999","Cytochrome c","Human",1,105,"Electron carrier, haem protein",[]),
 ("P10599","Thioredoxin","Human",1,105,"Redox protein",[]),
 ("P00441","Cu/Zn superoxide dismutase (SOD1)","Human",1,154,"ALS-linked antioxidant enzyme",[]),
 ("P00760","Trypsin","Bovine",24,246,"Mature protease chain (approx. activation cleavage)",[]),
 ("P04637","TP53 DNA-binding domain","Human",94,292,"Domain only — full TP53 is largely disordered outside domains",[]),
 ("P02768","Serum albumin","Human",25,609,"Mature chain (signal/propeptide removed)",[]),
 ("P62979","Ubiquitin (from RPS27A fusion)","Human",1,76,"Ubiquitin moiety of ubiquitin-40S ribosomal protein S27a",[]),
 ("P0DP23","Calmodulin-1","Human",2,149,"Calcium sensor (initiator Met removed)",[]),
 ("P60709","Actin, cytoplasmic 1","Human",1,375,"Cytoskeleton filament subunit",[]),
 ("P68363","Tubulin alpha-1B","Human",1,451,"Microtubule subunit",[]),
 ("P07437","Tubulin beta","Human",1,444,"Microtubule subunit",[]),
 ("P01112","HRas GTPase","Human",1,189,"Small GTPase, cancer signalling",[]),
 ("P01116","KRas GTPase","Human",1,189,"Small GTPase, cancer signalling",[]),
 ("P00533","EGFR kinase domain","Human",712,979,"Kinase domain only of the receptor",[]),
 ("P15056","BRAF kinase domain","Human",448,723,"Kinase domain only",[]),
 ("P0DTC2","SARS-CoV-2 spike RBD","SARS-CoV-2",331,531,"Receptor-binding domain only",[]),
 ("P02788","Lactoferrin","Human",20,710,"Mature chain (signal peptide removed); iron-binding",[]),
 ("P02787","Transferrin","Human",20,698,"Mature chain (signal peptide removed); iron transport",[]),
 ("P02647","Apolipoprotein A-I","Human",25,267,"Mature chain; HDL protein",[]),
 ("P01009","Alpha-1 antitrypsin","Human",25,418,"Mature chain; serpin",[]),
 ("P02741","C-reactive protein","Human",19,224,"Mature chain; inflammation marker",[]),
 ("P01375","TNF-alpha (soluble)","Human",77,233,"Soluble mature cytokine",[]),
 ("P01579","Interferon gamma","Human",24,166,"Mature cytokine (signal peptide removed)",[]),
 ("P60568","Interleukin-2","Human",21,153,"Mature cytokine (signal peptide removed)",[]),
 ("P10145","Interleukin-8 / CXCL8","Human",23,99,"Mature chemokine (signal peptide removed)",[]),
 ("P37840","Alpha-synuclein","Human",1,140,"Largely disordered — AlphaFold shape is low-confidence, shown honestly",[]),
 ("P0A6F5","GroEL chaperonin","E. coli",1,548,"Chaperonin subunit",[]),
 ("P0A6Y8","DnaK chaperone (Hsp70)","E. coli",1,638,"Hsp70 chaperone",[]),
 ("P00925","Enolase","Yeast",1,437,"Glycolysis enzyme",[]),
]

def fetch_json(url):
    with urllib.request.urlopen(url, timeout=60) as r: return json.load(r)

def parse_atoms(text_lines, lo, hi):
    residues, order, atoms = {}, [], []
    for line in text_lines:
        if not line.startswith("ATOM"): continue
        atom, rn, num = line[12:16].strip(), line[17:20].strip(), int(line[22:26])
        if rn not in AA3 or num < lo or (hi and num > hi): continue
        el = line[76:78].strip() or atom[0]
        if el == "H": continue
        xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        if num not in residues:
            residues[num] = {"num":num,"aa":AA3[rn],"aa3":rn,"atoms":{}}
            order.append(num)
        residues[num]["atoms"][atom] = xyz
        atoms.append((num, atom, el, xyz))
    res = [residues[n] for n in order if "CA" in residues[n]["atoms"]]
    idx = {r["num"]:i for i,r in enumerate(res)}
    atoms = [(idx[n],a,e,x) for n,a,e,x in atoms if n in idx]
    return res, atoms

def mesh(atoms_xyz, radii, atom_res, neigh, catalytic_idx, spacing):
    lo = atoms_xyz.min(0)-4; hi = atoms_xyz.max(0)+4
    shape = np.ceil((hi-lo)/spacing).astype(int)+1
    grid = np.stack(np.meshgrid(*[lo[i]+spacing*np.arange(shape[i]) for i in range(3)], indexing="ij"),-1).reshape(-1,3)
    tree = cKDTree(atoms_xyz)
    dists, idxs = tree.query(grid, k=8, workers=-1)
    sdf = (dists-radii[idxs]).min(1).reshape(shape)
    sdf = gaussian_filter(sdf, sigma=0.9)
    verts, faces, _, _ = marching_cubes(sdf, level=0.0, spacing=(spacing,)*3)
    verts = verts + lo
    _, nearest = tree.query(verts, k=1, workers=-1)
    v_res = atom_res[nearest]
    colors = np.zeros((len(verts),3),dtype=np.uint8)
    for i,r in enumerate(v_res):
        if r in catalytic_idx: c=COLORS["cat"]
        else:
            n=neigh[r]; c=COLORS["core"] if n>=21 else COLORS["mid"] if n>=15 else COLORS["surf"]
        colors[i]=c
    return verts.astype(np.float32), faces.astype(np.int32), colors, v_res.astype(np.int16)

def process(entry):
    acc,name,org,lo,hi,note,cat = entry
    out = os.path.join(ASSETS, f"{acc}.npz")
    work = os.path.join(CACHE, acc); os.makedirs(work, exist_ok=True)
    pdb_full = os.path.join(work,"model.pdb"); meta_f=os.path.join(work,"meta.json")
    if os.path.exists(pdb_full) and os.path.exists(meta_f):
        pred=json.load(open(meta_f))
    else:
        pred = fetch_json(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}")[0]
        urllib.request.urlretrieve(pred["pdbUrl"], pdb_full)
        json.dump(pred, open(meta_f,"w"))
    conf = None
    conf_f=os.path.join(work,"conf.json")
    if os.path.exists(conf_f): conf=json.load(open(conf_f))
    else:
        try:
            conf=fetch_json(pred["plddtDocUrl"])["confidenceScore"]; json.dump(conf,open(conf_f,"w"))
        except Exception: conf=None
    lines=open(pdb_full).readlines()
    # full length for conf offset: residues in full model
    full_res,_ = parse_atoms(lines,1,None)
    res, atoms = parse_atoms(lines, lo, hi or 10**9)
    L=len(res)
    cas=np.array([r["atoms"]["CA"] for r in res])
    d=np.linalg.norm(cas[:,None]-cas[None],axis=2)
    neigh=((d<10)&(np.abs(np.arange(L)[:,None]-np.arange(L)[None])>1)).sum(1)
    # pLDDT: conf indexed by full-model order; map by residue num position in full
    if conf and len(conf)==len(full_res):
        pos={r["num"]:i for i,r in enumerate(full_res)}
        plddt=np.array([conf[pos[r["num"]]] for r in res],dtype=np.float32)
    else:
        # B-factor column fallback
        bf={}
        for line in lines:
            if line.startswith("ATOM") and line[12:16].strip()=="CA":
                bf[int(line[22:26])]=float(line[60:66])
        plddt=np.array([bf.get(r["num"],0) for r in res],dtype=np.float32)
    # trimmed PDB for ProteinMPNN
    trim_pdb=os.path.join(work,"trim.pdb")
    with open(trim_pdb,"w") as f:
        for line in lines:
            if line.startswith("ATOM") and lo<=int(line[22:26])<=(hi or 10**9): f.write(line)
        f.write("END\n")
    mpnn_out=os.path.join(work,"mpnn"); probs_f=os.path.join(mpnn_out,"unconditional_probs_only","trim.npz")
    if not os.path.exists(probs_f):
        subprocess.run([sys.executable, os.path.join(LAB,"ProteinMPNN","protein_mpnn_run.py"),
            "--pdb_path",trim_pdb,"--pdb_path_chains","A","--out_folder",mpnn_out,
            "--num_seq_per_target","1","--seed","37","--unconditional_probs_only","1",
            "--suppress_print","1"],check=True,capture_output=True,text=True)
    logp=np.load(probs_f)["log_p"][0][:,:20]
    probs=np.exp(logp); probs=probs/probs.sum(1,keepdims=True)
    seq="".join(r["aa"] for r in res)
    pred_aa=np.array([AA[i] for i in probs.argmax(1)])
    recovery=float((pred_aa==np.array(list(seq))).mean())
    atoms_xyz=np.array([a[3] for a in atoms],dtype=np.float32)
    radii=np.array([VDW.get(a[2],1.6) for a in atoms])
    atom_res=np.array([a[0] for a in atoms])
    spacing=0.65 if L<=300 else 0.85 if L<=550 else 1.05
    cat_idx={i for i,r in enumerate(res) if r["num"] in cat}
    verts,faces,colors,v_res=mesh(atoms_xyz,radii,atom_res,neigh,cat_idx,spacing)
    # Real ProteinMPNN autoregressive sampled designs (precomputed locally)
    designs=[]
    samp_out=os.path.join(work,"sample"); seq_f=os.path.join(samp_out,"seqs","trim.fa")
    if os.environ.get("SAMPLE_DESIGNS")=="1" and not os.path.exists(seq_f):
        subprocess.run([sys.executable, os.path.join(LAB,"ProteinMPNN","protein_mpnn_run.py"),
            "--pdb_path",trim_pdb,"--pdb_path_chains","A","--out_folder",samp_out,
            "--num_seq_per_target","10","--batch_size","5","--sampling_temp","0.1","--seed","37",
            "--suppress_print","1"],check=True,capture_output=True,text=True)
    if os.path.exists(seq_f):
        cur=[]
        for line in open(seq_f):
            line=line.strip()
            if line.startswith(">"):
                if cur: designs.append("".join(cur)); cur=[]
            elif line: cur.append(line)
        if cur: designs.append("".join(cur))
        designs=[d for d in designs if len(d)==L][1:21]  # first is native
    np.savez_compressed(out,
        ca=cas.astype(np.float32), atoms=atoms_xyz, atom_res=atom_res.astype(np.int16),
        probs=probs.astype(np.float16), plddt=plddt.astype(np.float16),
        neigh=neigh.astype(np.int16), nums=np.array([r["num"] for r in res],dtype=np.int16),
        verts=verts, faces=faces, colors=colors, residue_idx=v_res)
    meta=dict(accession=acc,name=name,organism=org,note=note,length=L,sequence=seq,
              trim=[lo,hi],recovery=round(recovery,4),
              mean_plddt=round(float(plddt.mean()),1),
              catalytic=[int(i) for i in sorted(cat_idx)],
              file=f"{acc}.npz", size_kb=round(os.path.getsize(out)/1024),
              mesh_verts=int(len(verts)), mesh_faces=int(len(faces)), designs=designs)
    print(acc,name,L,f"rec={recovery:.3f}",f"plddt={plddt.mean():.0f}",meta["size_kb"],"KB",flush=True)
    return meta

def main():
    only=sys.argv[1:] or None
    index=[]
    for e in LIBRARY:
        if only and e[0] not in only: continue
        try: index.append(process(e))
        except Exception as ex: print("FAILED",e[0],repr(ex),flush=True)
    if not only:
        json.dump(index,open(os.path.join(ASSETS,"index.json"),"w"),indent=1)
        print("TOTAL",len(index),"proteins, assets MB",
              round(sum(m["size_kb"] for m in index)/1024,2))

if __name__=="__main__": main()
