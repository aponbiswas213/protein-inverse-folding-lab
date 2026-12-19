"""Shared fixture builders for protein platform core tests."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_serial = [0]


def pdb_atom(record="ATOM", atom="CA", altloc=" ", resname="ALA", chain="A",
             resnum=1, icode=" ", xyz=(0.0, 0.0, 0.0), occ=1.0, b=50.0,
             element="C"):
    _serial[0] += 1
    x, y, z = xyz
    return (f"{record:<6}{_serial[0]:5d} {atom:^4s}{altloc:1s}{resname:3s} "
            f"{chain:1s}{resnum:4d}{icode:1s}   {x:8.3f}{y:8.3f}{z:8.3f}"
            f"{occ:6.2f}{b:6.2f}          {element:>2s}  ")


def pdb_residue(resname="ALA", chain="A", resnum=1, icode=" ", base=0.0,
                b=50.0, atoms=("N", "CA", "C", "O", "CB"), record="ATOM"):
    elements = {"N": "N", "CA": "C", "C": "C", "O": "O", "CB": "C",
                "SE": "SE", "SD": "S", "SG": "S"}
    lines = []
    for i, atom in enumerate(atoms):
        lines.append(pdb_atom(
            record=record, atom=atom, resname=resname, chain=chain,
            resnum=resnum, icode=icode,
            xyz=(base + i * 1.4, base + i * 0.3, base),
            b=b, element=elements.get(atom, "C")))
    return lines


def simple_pdb(n=6, chain="A", start=1, b=50.0):
    resnames = ["ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE",
                "LYS", "LEU", "MET", "ASN"]
    lines = []
    for i in range(n):
        lines += pdb_residue(resnames[i % len(resnames)], chain=chain,
                             resnum=start + i, base=i * 3.8, b=b)
    return "\n".join(lines) + "\nEND\n"


MMCIF_HEADER = """data_test
_entry.id TEST
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
"""


def cif_row(group="ATOM", atom="CA", alt=".", comp="ALA", label_asym="A",
            label_seq=1, icode="?", xyz=(0.0, 0.0, 0.0), occ=1.0, b=50.0,
            auth_seq=None, auth_comp=None, auth_asym=None, model=1,
            element="C"):
    _serial[0] += 1
    x, y, z = xyz
    return (f"{group} {_serial[0]} {element} {atom} {alt} {comp} "
            f"{label_asym} 1 {label_seq} {icode} {x:.3f} {y:.3f} {z:.3f} "
            f"{occ:.2f} {b:.2f} {auth_seq if auth_seq is not None else label_seq} "
            f"{auth_comp or comp} {auth_asym or label_asym} {atom} {model}")


def cif_residue(comp="ALA", chain="A", seq=1, base=0.0, b=50.0, model=1,
                atoms=("N", "CA", "C", "O")):
    elements = {"N": "N", "CA": "C", "C": "C", "O": "O"}
    return [cif_row(atom=a, comp=comp, label_asym=chain, label_seq=seq,
                    xyz=(base + i * 1.4, base, base), b=b, model=model,
                    element=elements[a])
            for i, a in enumerate(atoms)]


def simple_cif(n=4, chain="A"):
    comps = ["ALA", "CYS", "ASP", "GLU"]
    rows = []
    for i in range(n):
        rows += cif_residue(comps[i], chain=chain, seq=i + 1, base=i * 3.8)
    return MMCIF_HEADER + "\n".join(rows) + "\n#\n"
