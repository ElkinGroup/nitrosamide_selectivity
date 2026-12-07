"""
Stage 3/4: extract descriptors from finished calculations and compile into a descriptor table

reads   output/prepared/manifest.csv
        output/jobs/<job>/final.xyz
        output/jobs/<job>/job.out
writes  output/descriptors.csv

descriptors.csv contains one row per candidate amide site, not per molecule
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
from morfeus import BuriedVolume, Sterimol, read_xyz
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds


ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "output"
PREPDIR = OUTDIR / "prepared"
JOBDIR = OUTDIR / "jobs"

# SMARTS query for a nitrosatable amide: either primary or secondary
PATT = Chem.MolFromSmarts("O=[CX3][NX3;!H0]")
VBUR_R = 3.5  # radius of the buried volume sphere (Å)

# regex for loewdin/mulliken, hirshfeld, and mayer respectively
# reader functions will locate the last match in the file (final geometry)
RE_CHARGE = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,2})\s*:\s*(-?\d+\.\d+)")
RE_HIRSHFELD = re.compile(r"^\s*(\d+)\s+([A-Za-z]{1,2})\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")
RE_MAYER = re.compile(r"B\(\s*(\d+)-([A-Za-z]{1,2})\s*,\s*(\d+)-([A-Za-z]{1,2})\s*\)\s*:\s*(-?\d+\.\d+)")

# three reader functions below find loewdin, mulliken, hirshfeld, and mayer descriptors from the job outputs

def read_charges(text, header, n_atoms):
    """Find the last Mulliken or Loewdin charge block."""
    head = text.rfind(header)
    elements = []
    charges = []
    lines = text[head:].splitlines()
    for line in lines:
        match = RE_CHARGE.match(line)
        if match:
            elements.append(match.group(2))
            charges.append(float(match.group(3)))
            if len(charges) == n_atoms:
                break
    if len(charges) != n_atoms:
        return None, None
    return elements, np.array(charges)


def read_hirshfeld(text, n_atoms):
    """Find the last Hirshfeld charge block."""
    head = text.rfind("HIRSHFELD ANALYSIS")
    elements = []
    charges = []
    lines = text[head:].splitlines()
    for line in lines:
        match = RE_HIRSHFELD.match(line)
        if match:
            elements.append(match.group(2))
            charges.append(float(match.group(3)))
            if len(charges) == n_atoms:
                break
    if len(charges) != n_atoms:
        return None, None
    return elements, np.array(charges)


def read_mayer(text):
    """Find the last Mayer bond order block."""
    head = text.rfind("Mayer bond orders larger than")
    bond_orders = {}
    lines = text[head:].splitlines()
    for line in lines:
        matches = RE_MAYER.findall(line)
        for i, _element_i, j, _element_j, bond_order_ij in matches:
            i = int(i)
            j = int(j)
            bond_orders[(min(i, j), max(i, j))] = float(bond_order_ij)
    if bond_orders:
        return bond_orders
    else:
        return None

# two checks below to make sure nothing broke during optimization

def check_atom_order(smiles, elements, label):
    """Check that the parsed atom order matched the canonical order in manifest."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    expected = [atom.GetSymbol() for atom in mol.GetAtoms()]
    if expected != list(elements):
        raise ValueError(f"{label}: atom order does not match {smiles!r}")


def check_connectivity(smiles, xyz_file, job):
    """Check that final geometry preserved molecular connectivity."""
    mol_smiles = Chem.AddHs(Chem.MolFromSmiles(smiles))
    mol_xyz = Chem.MolFromXYZFile(str(xyz_file))
    rdDetermineBonds.DetermineConnectivity(mol_xyz)
    bonds_smiles = set()
    for bond in mol_smiles.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bonds_smiles.add((min(i, j), max(i, j)))
    bonds_xyz = set()
    for bond in mol_xyz.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bonds_xyz.add((min(i, j), max(i, j)))
    if bonds_smiles != bonds_xyz:
        raise ValueError(f"{job}: final geometry connectivity does not match SMILES")


def main():
    """walk the manifest and write one row per amide site
    two files are opened per molecule:
    final.xyz   : for coordinates for steric descriptors
    job.out     : for the charges and bond orders for electronic descriptors"""
    rows = []
    manifest = pd.read_csv(PREPDIR / "manifest.csv")

    for job_info in manifest.itertuples():
        job = str(job_info.job)
        smiles = str(job_info.smiles)  # already canonicalised by prepare_jobs.py
        job_dir = JOBDIR / job
        xyz_file = job_dir / "final.xyz"
        out_file = job_dir / "job.out"
        text = out_file.read_text(encoding="utf-8", errors="replace")

        elements, coords = read_xyz(xyz_file)
        n_atoms = len(elements)
        elements_loew, q_loew = read_charges(text, "LOEWDIN ATOMIC CHARGES", n_atoms)
        elements_mull, q_mull = read_charges(text, "MULLIKEN ATOMIC CHARGES", n_atoms)
        elements_hirsh, q_hirsh = read_hirshfeld(text, n_atoms)
        bond_orders = read_mayer(text)

        mol = Chem.MolFromSmiles(smiles)
        mol_h = Chem.AddHs(mol)

        check_atom_order(smiles, elements, f"{job} geometry")
        check_atom_order(smiles, elements_loew, f"{job} Loewdin")
        check_atom_order(smiles, elements_mull, f"{job} Mulliken")
        check_atom_order(smiles, elements_hirsh, f"{job} Hirshfeld")
        check_connectivity(smiles, xyz_file, job)

        # for each amide site in a molecule, extract all descriptors of that molecule
        # then append to rows
        for i_O, i_C, i_N in mol.GetSubstructMatches(PATT):
            i_H_list = []

            for atom in mol_h.GetAtomWithIdx(i_N).GetNeighbors():
                if atom.GetAtomicNum() == 1:
                    i_H_list.append(atom.GetIdx())

            L_NH_values = []
            B1_NH_values = []
            B5_NH_values = []
            NH_bond_orders = []

            for i_H in i_H_list:  # both Hs of a primary amide are considered
                sterimol_nh = Sterimol(elements, coords, i_H + 1, i_N + 1)
                L_NH_values.append(float(sterimol_nh.L_value))
                B1_NH_values.append(float(sterimol_nh.B_1_value))
                B5_NH_values.append(float(sterimol_nh.B_5_value))
                pair_nh = (min(i_N, i_H), max(i_N, i_H))
                NH_bond_orders.append(bond_orders[pair_nh])

            sterimol_CO = Sterimol(elements, coords, i_O + 1, i_C + 1)

            pair_CO = (min(i_C, i_O), max(i_C, i_O))
            pair_CN = (min(i_C, i_N), max(i_C, i_N))

            vbur_N = BuriedVolume(elements, coords, i_N + 1, radius=VBUR_R, include_hs=True)
            vbur_C = BuriedVolume(elements, coords, i_C + 1, radius=VBUR_R, include_hs=True)
            vbur_O = BuriedVolume(elements, coords, i_O + 1, radius=VBUR_R, include_hs=True)

            rows.append(
                dict(
                    job=job,
                    smiles=smiles,
                    idx_O=i_O,
                    idx_C=i_C,
                    idx_N=i_N,
                    n_atoms=n_atoms,
                    n_NH=len(i_H_list),
                    geom_level=str(job_info.geom_level),
                    vbur_N=float(vbur_N.fraction_buried_volume),
                    vbur_C=float(vbur_C.fraction_buried_volume),
                    vbur_O=float(vbur_O.fraction_buried_volume),
                    L_NH_min=min(L_NH_values),
                    L_NH_max=max(L_NH_values),
                    B1_NH_min=min(B1_NH_values),
                    B1_NH_max=max(B1_NH_values),
                    B5_NH_min=min(B5_NH_values),
                    B5_NH_max=max(B5_NH_values),
                    L_CO=float(sterimol_CO.L_value),
                    B1_CO=float(sterimol_CO.B_1_value),
                    B5_CO=float(sterimol_CO.B_5_value),
                    qN_loew=float(q_loew[i_N]),
                    qC_loew=float(q_loew[i_C]),
                    qO_loew=float(q_loew[i_O]),
                    qN_mull=float(q_mull[i_N]),
                    qC_mull=float(q_mull[i_C]),
                    qO_mull=float(q_mull[i_O]),
                    qN_hirsh=float(q_hirsh[i_N]),
                    qC_hirsh=float(q_hirsh[i_C]),
                    qO_hirsh=float(q_hirsh[i_O]),
                    mayer_CO=bond_orders[pair_CO],
                    mayer_CN=bond_orders[pair_CN],
                    mayer_NH_min=float(np.min(NH_bond_orders)),
                    mayer_NH_max=float(np.max(NH_bond_orders)),
                )
            )

    # after descriptors have been extracted for all molecules, save as a table (descriptors.csv)
    descriptors = pd.DataFrame(rows)
    descriptors.to_csv(OUTDIR / "descriptors.csv", index=False, lineterminator="\n")

    print(f"{len(descriptors)} amide site(s) written")


if __name__ == "__main__":
    main()