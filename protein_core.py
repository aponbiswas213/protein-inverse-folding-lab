"""Core protein platform logic: PDB parsing, burial, surface mesh,
Apon GNN (NumPy inference, exported weights), AlphaFold/UniProt fetch,
design sampling. No torch required at runtime."""
import json, math, os, urllib.parse, urllib.request
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
       'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
       'THR':'T','TRP':'W','TYR':'Y','VAL':'V','MSE':'M','SEC':'C','PYL':'K'}
VDW = {"C":1.70,"N":1.55,"O":1.52,"S":1.80,"SE":1.90,"P":1.80}
COLORS = {"core":(36,86,214),"mid":(10,166,166),"surf":(245,130,11),"cat":(224,35,24)}
HERE = os.path.dirname(os.path.abspath(__file__))

def parse_pdb_text(text, chain=None):
    """Return dict with seq, nums, ca, backbone[N,CA,C,O], atoms, atom_res, plddt(B-factor), chains list."""
    residues, order, atoms, chains = {}, [], [], []
    for line in text.splitlines():
        if line.startswith("MODEL") and order and chain is None:
            pass
        if not line.startswith("ATOM"):
            continue
        ch = line[21].strip() or "A"
        if ch not in chains: chains.append(ch)
        if chain is not None and ch != chain: continue
        atom, rn = line[12:16].strip(), line[17:20].strip()
        try: num = int(line[22:26])
        except ValueError: continue
        if rn not in AA3: continue
        el = line[76:78].strip() if len(line) > 76 else ""
        el = el or ''.join(c for c in atom if c.isalpha())[:1]
        if el == "H": continue
        try: xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError: continue
        key = (ch, num, line[26].strip())
        if key not in residues:
            residues[key] = {"num":num,"aa":AA3[rn],"aa3":rn,"atoms":{},"bf":0.0}
            order.append(key)
        residues[key]["atoms"][atom] = xyz
        if atom == "CA":
            try: residues[key]["bf"] = float(line[60:66])
            except ValueError: pass
        atoms.append((key, atom, el, xyz))
    if chain is None and len(chains) > 1:
        # default first chain with most residues
        counts = {}
        for k in order: counts[k[0]] = counts.get(k[0],0)+1
        chain = max(counts, key=counts.get)
        return parse_pdb_text(text, chain=chain) | {"chains":chains, "chain":chain}
    res = [residues[k] for k in order if "CA" in residues[k]["atoms"]]
    idx = {k:i for i,k in enumerate(order) if "CA" in residues[k]["atoms"]}
    atoms = [(idx[k],a,e,x) for k,a,e,x in atoms if k in idx]
    if not res: raise ValueError("No protein residues with CA atoms found in PDB.")
    ca = np.array([r["atoms"]["CA"] for r in res], dtype=np.float64)
    backbone = np.array([[r["atoms"].get(a, r["atoms"]["CA"]) for a in ("N","CA","C","O")]
                         for r in res], dtype=np.float64)
    L = len(res)
    d = np.linalg.norm(ca[:,None]-ca[None], axis=2)
    neigh = ((d<10)&(np.abs(np.arange(L)[:,None]-np.arange(L)[None])>1)).sum(1)
    return dict(seq="".join(r["aa"] for r in res), aa3=[r["aa3"] for r in res],
                nums=np.array([r["num"] for r in res]), ca=ca, backbone=backbone,
                atoms=np.array([a[3] for a in atoms],dtype=np.float64),
                atom_res=np.array([a[0] for a in atoms]),
                atom_el=[a[2] for a in atoms], atom_name=[a[1] for a in atoms],
                plddt=np.array([r["bf"] for r in res],dtype=np.float64),
                neigh=neigh, chains=chains, chain=chain or (chains[0] if chains else "A"))

def features25(ca):
    """Same 25 backbone-geometry features as training/train_model.py."""
    L=len(ca); d=np.linalg.norm(ca[:,None]-ca[None],axis=2)
    idx=np.arange(L); sep=np.abs(idx[:,None]-idx[None]); far=sep>1
    counts={r:((d<r)&far).sum(1).astype(float) for r in (6,8,10,12,14)}
    nn=np.sort(np.where(far,d,np.inf),axis=1)[:,:8]; nn=np.where(np.isfinite(nn),nn,30.0)
    contacts=(d<10)&far
    mean_sep=np.where(contacts.sum(1)>0,(sep*contacts).sum(1)/np.maximum(contacts.sum(1),1),0.0)
    density=(np.exp(-(d/8.0)**2)*far).sum(1)
    cent=ca.mean(0); rg=np.sqrt(((ca-cent)**2).sum(1).mean())+1e-6
    dist_cent=np.linalg.norm(ca-cent,axis=1)/rg
    feats=[]
    for i in range(L):
        if 0<i<L-1:
            v1,v2=ca[i-1]-ca[i],ca[i+1]-ca[i]
            angle=math.acos(np.clip(np.dot(v1,v2)/(np.linalg.norm(v1)*np.linalg.norm(v2)+1e-9),-1,1))
        else: angle=1.9
        if 1<i<L-1:
            b1,b2,b3=ca[i-1]-ca[i-2],ca[i]-ca[i-1],ca[i+1]-ca[i]
            n1=np.cross(b1,b2); n2=np.cross(b2,b3)
            tors=math.atan2(np.dot(np.cross(n1,b2/(np.linalg.norm(b2)+1e-9)),n2),np.dot(n1,n2)+1e-9)
        else: tors=0.0
        dd=lambda k: float(d[i,i+k]) if i+k<L else 15.0
        nb=ca[contacts[i]]-ca[i]
        if len(nb)>=4:
            ev=np.sort(np.linalg.eigvalsh(np.cov(nb.T)))[::-1]
            an1=ev[1]/(ev[0]+1e-9); an2=ev[2]/(ev[0]+1e-9)
        else: an1=an2=1.0
        feats.append([counts[r][i] for r in (6,8,10,12,14)]+list(nn[i])+
            [mean_sep[i],density[i],angle,math.cos(tors),math.sin(tors),
             dd(2),dd(3),dd(4),dist_cent[i],i/max(L-1,1),an1,an2])
    return np.array(feats,dtype=np.float32), counts[10].astype(int)

def build_graph(coords,k=20):
    L=len(coords); ca=coords[:,1]
    d=np.linalg.norm(ca[:,None]-ca[None],axis=2); np.fill_diagonal(d,np.inf)
    kk=min(k,L-1)
    nbr=np.argpartition(d,kk-1,axis=1)[:,:kk]
    order=np.argsort(np.take_along_axis(d,nbr,axis=1),axis=1)
    nbr=np.take_along_axis(nbr,order,axis=1)
    dst=np.repeat(np.arange(L),kk); src=nbr.reshape(-1)
    v1=coords[:,0]-coords[:,1]; v2=coords[:,2]-coords[:,1]
    v1/=np.linalg.norm(v1,axis=1,keepdims=True)+1e-9
    v2/=np.linalg.norm(v2,axis=1,keepdims=True)+1e-9
    m=v1+v2; m/=np.linalg.norm(m,axis=1,keepdims=True)+1e-9
    n=np.cross(v1,v2); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9
    t=np.cross(n,m); frames=np.stack([m,n,t],axis=1)
    delta=ca[src]-ca[dst]; dist=np.linalg.norm(delta,axis=1)+1e-9
    direction=np.einsum('eai,ei->ea',frames[dst],delta/dist[:,None])
    pair=np.stack([np.exp(-(np.linalg.norm(coords[dst,a]-coords[src,b],axis=1)/8.0)**2)
                   for a in range(3) for b in range(3)],axis=1)
    align=np.einsum('eai,eai->ea',frames[dst],frames[src])
    sep=(src-dst).astype(float)
    sep_feats=[np.clip(sep,-32,32)/32.0,np.log1p(np.abs(sep))/math.log(401)]+[(sep==s).astype(float) for s in (-4,-3,-2,-1,1,2,3,4)]
    edge=np.concatenate([direction,(dist/10)[:,None],np.exp(-(dist/6)**2)[:,None],
                         pair,align,np.stack(sep_feats,axis=1)],axis=1)
    return src,dst,edge.astype(np.float32),kk

def _gelu(x): return 0.5*x*(1+np.tanh(math.sqrt(2/math.pi)*(x+0.044715*x**3)))
def _lin(x,w,b): return x@w.T+b
def _ln(x,w,b,eps=1e-5):
    mu=x.mean(1,keepdims=True); var=x.var(1,keepdims=True)
    return (x-mu)/np.sqrt(var+eps)*w+b

_GNN=None
def gnn_probs(parsed):
    """Apon's own GNN (19.8% top-1 held-out) NumPy inference. Returns probs Lx20."""
    global _GNN
    if _GNN is None:
        with np.load(os.path.join(HERE,"assets","gnn_weights.npz")) as z:
            _GNN={k:z[k] for k in z.files}
    W=_GNN; X,_=features25(parsed["ca"])
    x=(X-W["mu"])/W["sd"]
    src,dst,edge,kk=build_graph(parsed["backbone"],k=20)
    h=_gelu(_lin(x,W["encoder.0.weight"],W["encoder.0.bias"]))
    for li in range(2):
        m=_gelu(_lin(h,W[f"msg_h.{li}.weight"],W[f"msg_h.{li}.bias"])[src]
                +_lin(edge,W[f"msg_e.{li}.weight"],W[f"msg_e.{li}.bias"]))
        agg=np.zeros_like(h); np.add.at(agg,dst,m); agg/=kk
        upd=_lin(_gelu(_lin(np.concatenate([h,agg],axis=1),
                    W[f"upd_mlps.{li}.0.weight"],W[f"upd_mlps.{li}.0.bias"])),
                 W[f"upd_mlps.{li}.3.weight"],W[f"upd_mlps.{li}.3.bias"])
        h=_ln(h+upd,W[f"norms.{li}.weight"],W[f"norms.{li}.bias"])
    logits=_lin(_gelu(_lin(h,W["head.0.weight"],W["head.0.bias"])),
                W["head.3.weight"],W["head.3.bias"])
    e=np.exp(logits-logits.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)

def surface_mesh(parsed, catalytic_idx=()):
    """Molecular surface via SDF+marching cubes if scipy/skimage available,
    else union-of-spheres mesh. Returns verts,faces,colors,residue_idx,method."""
    atoms=parsed["atoms"]; atom_res=parsed["atom_res"]; neigh=parsed["neigh"]
    radii=np.array([VDW.get(e,1.6) for e in parsed["atom_el"]])
    L=len(parsed["seq"])
    try:
        from scipy.ndimage import gaussian_filter
        from scipy.spatial import cKDTree
        from skimage.measure import marching_cubes
        spacing=0.7 if L<=350 else 0.9 if L<=700 else 1.15
        lo=atoms.min(0)-4; hi=atoms.max(0)+4
        shape=np.ceil((hi-lo)/spacing).astype(int)+1
        if np.prod(shape)>4_000_000:  # coarsen huge proteins
            spacing*= (np.prod(shape)/4_000_000)**(1/3)
            shape=np.ceil((hi-lo)/spacing).astype(int)+1
        grid=np.stack(np.meshgrid(*[lo[i]+spacing*np.arange(shape[i]) for i in range(3)],indexing="ij"),-1).reshape(-1,3)
        tree=cKDTree(atoms)
        verts_all=[]
        sdf=np.empty(len(grid),dtype=np.float32)
        for s in range(0,len(grid),200_000):
            dists,idxs=tree.query(grid[s:s+200_000],k=8)
            sdf[s:s+200_000]=(dists-radii[idxs]).min(1)
        sdf=gaussian_filter(sdf.reshape(shape),sigma=0.9)
        verts,faces,_,_=marching_cubes(sdf,level=0.0,spacing=(spacing,)*3)
        verts=verts+lo
        _,nearest=tree.query(verts,k=1)
        v_res=atom_res[nearest]; method=f"marching-cubes molecular surface ({spacing:.2f} Å grid)"
    except Exception:
        # Icosahedron sphere per atom (20 faces), smooth-shaded space-filling
        t=(1+math.sqrt(5))/2
        ico=np.array([[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],[0,-1,-t],[0,1,-t],
                      [t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]],dtype=float)
        ico/=np.linalg.norm(ico,axis=1,keepdims=True)
        faces0=np.array([[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],[11,10,2],
                         [10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],[4,9,5],
                         [2,4,11],[6,2,10],[8,6,7],[9,8,1]])
        verts=(atoms[:,None,:]+ico[None,:,:]*radii[:,None,None]*0.92).reshape(-1,3)
        faces=(faces0[None,:,:]+(np.arange(len(atoms))*12)[:,None,None]).reshape(-1,3)
        v_res=np.repeat(atom_res,12); method="space-filling sphere union (fallback)"
    colors=np.zeros((len(verts),3),dtype=np.uint8)
    cat=set(catalytic_idx)
    for i,r in enumerate(v_res):
        if r in cat: c=COLORS["cat"]
        else:
            n=neigh[r]; c=COLORS["core"] if n>=21 else COLORS["mid"] if n>=15 else COLORS["surf"]
        colors[i]=c
    return verts.astype(np.float32),faces.astype(np.int32),colors,v_res.astype(np.int32),method

def fetch_alphafold(accession):
    acc=accession.strip().upper()
    url=f"https://alphafold.ebi.ac.uk/api/prediction/{urllib.parse.quote(acc)}"
    with urllib.request.urlopen(url,timeout=30) as r: pred=json.load(r)
    if not pred: raise ValueError(f"No AlphaFold model for {acc}")
    p=pred[0]
    with urllib.request.urlopen(p["pdbUrl"],timeout=60) as r: text=r.read().decode()
    return text,p

def search_uniprot(query,size=12):
    q=urllib.parse.urlencode(dict(query=query,fields="accession,id,protein_name,organism_name,length,reviewed",
                                  format="json",size=size))
    req=urllib.request.Request(f"https://rest.uniprot.org/uniprotkb/search?{q}",
                               headers={"User-Agent":"protein-inverse-folding-lab"})
    with urllib.request.urlopen(req,timeout=30) as r: data=json.load(r)
    out=[]
    for e in data.get("results",[]):
        name=""
        try: name=e["proteinDescription"]["recommendedName"]["fullName"]["value"]
        except Exception:
            try: name=e["proteinDescription"]["submissionNames"][0]["fullName"]["value"]
            except Exception: pass
        out.append(dict(accession=e["primaryAccession"],id=e.get("uniProtkbId",""),
                        name=name,organism=e.get("organism",{}).get("scientificName",""),
                        length=e.get("sequence",{}).get("length",""),
                        reviewed="reviewed" in e.get("entryType","")))
    return out

def sample_designs(probs,wt,temp,n,seed=37,fixed=()):
    """Independent per-position sampling from p(AA|backbone) at temperature.
    Honest label: not autoregressive ProteinMPNN sampling."""
    rng=np.random.default_rng(seed)
    p=np.clip(np.asarray(probs,dtype=float),1e-12,None)
    q=p**(1.0/max(temp,0.01)); q/=q.sum(1,keepdims=True)
    cdf=np.cumsum(q,axis=1)
    designs=[]
    for _ in range(n):
        u=rng.random(len(wt))
        idx=(u[:,None]>cdf).sum(1)
        seq=list("".join(AA[i] for i in idx))
        for i in fixed:
            if 0<=i<len(wt): seq[i]=wt[i]
        designs.append("".join(seq))
    return designs

def design_scores(designs,wt,probs):
    p=np.clip(np.asarray(probs,dtype=float),1e-12,None)
    out=[]
    for d in designs:
        idx=[AA.index(a) for a in d]
        out.append(dict(identity=float(np.mean([a==b for a,b in zip(d,wt)])),
                        mean_logp=float(np.mean(np.log(p[np.arange(len(d)),idx]))),
                        mutations=int(sum(a!=b for a,b in zip(d,wt)))))
    return out
