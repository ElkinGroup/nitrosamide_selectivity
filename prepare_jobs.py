"""
Stage 1/4: from a reaction csv, prepare all files required for one calculation per molecule

reads   data/smiles_raw.csv, or the files given to --train / --predict
        data/seeds/<InChIKey>.xyz       initial geometries for selected molecules which have axial and/or planar chiral configurations not encoded in SMILES
writes  output/rxns_train.csv
        output/rxns_predict.csv
        output/prepared/manifest.csv    tracks each molecule to be submitted
        output/prepared/<InChIKey>/     one directory per unique molecule
        output/run_job.py               a copy of the in-job worker
"""

from pathlib import Path
import shutil
import argparse
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem


ROOT = Path(__file__).resolve().parent
RAWDIR = ROOT / "data"
OUTDIR = ROOT / "output"
PREPDIR = OUTDIR / "prepared"
SEEDDIR = RAWDIR / "seeds"
SH_TEMPLATE = ROOT / "run.sh"
RUN_JOB = ROOT / "run_job.py"
SMILES_RAW = RAWDIR / "smiles_raw.csv"

KW_OPT = "! r2SCAN-3c CPCM(dichloromethane) Opt Freq Hirshfeld NoAutoStart"  # DFT OPT+FREQ command
KW_SP = "! r2SCAN-3c CPCM(dichloromethane) SP Hirshfeld NoAutoStart"  # DFT SP command
MAXCORE = 3000
BIG_ATOMS = 150  # threshold for running DFT SP instead of DFT OPT+FREQ
XTB_MAX_TRIES = 3  # number of tries allotted for xTB to find a minimum
DFT_MAX_TRIES = 3  # number of tries allotted for DFT to find a minimum
IMAG_CUTOFF = -25.0  # threshold for tolerated residual imaginary frequency (cm-1)
AMPL = 0.30  # maximum displacement of any atom during kick (Å)


def canon_frags(smiles):
    """Convert raw multi-fragment SMILES into sorted list of per-fragment canonicalised SMILES.
    Input SMILES are assumed to be raw (noncanonical), so all input SMILES are canonicalised first."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"failed to convert SMILES to mol: {smiles!r}")
    mol_frags = Chem.GetMolFrags(mol, asMols=True)
    smiles_frags = [Chem.MolToSmiles(i) for i in mol_frags]  # also canonicalises
    return sorted(smiles_frags)


def canon_rxns(df, pdts):
    """Canonicalise the SMILES in a reaction dataframe (df_train or df_predict).
    After running this function, raw SMILES are never touched again.
    pdts=True for training reactions, wherein a nitrosated product is required to determine winner."""
    smiles_sm_canon = []
    for smiles in df["smiles_sm"]:
        smiles_canon_frags = canon_frags(str(smiles))
        smiles_sm_canon.append(".".join(smiles_canon_frags))
    df["smiles_sm"] = smiles_sm_canon
    if pdts:  # canonicalises smiles_pdt, which is required for training reactions
        smiles_pdt_canon = []
        for smiles in df["smiles_pdt"]:
            smiles_canon_frags = canon_frags(str(smiles))
            smiles_pdt_canon.append(".".join(smiles_canon_frags))
        df["smiles_pdt"] = smiles_pdt_canon
    return df


def embed_seed(mol):
    """Build a 3D starting geometry: ETKDG distance geometry, then MMFF. This is the input geometry for xTB optimization."""
    mol_h = Chem.AddHs(mol)  # add explicit hydrogens which are not present in SMILES string

    # Retries with random initial coordinates (use_random_coords) if standard ETKDG embedding fails.
    for use_random_coords in (False, True):
        params = AllChem.ETKDGv3()
        params.randomSeed = 42  # seed for reproducibility
        params.useRandomCoords = use_random_coords
        status_embed = AllChem.EmbedMolecule(mol_h, params)
        if status_embed != -1:
            break
    else:
        raise ValueError(f"failed to embed ETKDG: {Chem.MolToSmiles(mol)!r}")

    status_mmff = AllChem.MMFFOptimizeMolecule(mol_h, maxIters=2000)  # optimize the ETKDG embedded geometry with MMFF
    if status_mmff != 0:
        raise ValueError(f"failed to optimize MMFF: {Chem.MolToSmiles(mol)!r}")
    
    return mol_h


def read_seed(mol, file_seed):
    """Read a supplied initial geometry instead of embedding from SMILES.
    Used for substrates with stereogenic elements not encoded in SMILES (axial and/or planar chirality)."""
    mol_h = Chem.AddHs(mol)  # add explicit hydrogens which are not present in SMILES string
    mol_xyz = Chem.MolFromXYZFile(str(file_seed))
    atoms_expected = [atom.GetSymbol() for atom in mol_h.GetAtoms()]
    atoms_found = [atom.GetSymbol() for atom in mol_xyz.GetAtoms()]
    if atoms_expected != atoms_found:
        raise ValueError(f"{file_seed.name} atom order does not match SMILES {Chem.MolToSmiles(mol)!r}")
    conformer = mol_xyz.GetConformer()
    mol_h.AddConformer(conformer)
    return mol_h


def write_job_files(job_dir, key, mol_h, frag, charge, n_atoms, nprocs, walltime, mode, template):
    """
    Write the following four job files for each job molecule in its own directory:

    init.xyz   : this molecule's starting geometry
    smiles.txt : this molecule's canonical SMILES
    job.inp    : this molecule's ORCA input file
    run.sh     : this molecule's copy of the job script
    """
    file_xyz = job_dir / "init.xyz"
    file_smiles = job_dir / "smiles.txt"
    file_inp = job_dir / "job.inp"
    file_sh = job_dir / "run.sh"

    xyz_block = Chem.MolToXYZBlock(mol_h, precision=6)
    file_xyz.write_text(xyz_block, encoding="utf-8", newline="\n")

    file_smiles.write_text(f"{frag}\n", encoding="utf-8", newline="\n")

    if mode == "opt":
        keywords = KW_OPT
    else:
        keywords = KW_SP

    orca_inp = (
        f"{keywords}\n"
        f"%pal nprocs {nprocs} end\n"
        f"%maxcore {MAXCORE}\n"
        f"* xyzfile {charge} 1 geom.xyz\n"
    )
    file_inp.write_text(orca_inp, encoding="utf-8", newline="\n")

    # every @@TOKEN@@ is replaced in the run.sh file with the corresponding strings for each molecule
    run_script = (
        template
        .replace("@@KEY@@", key)
        .replace("@@CHARGE@@", str(charge))
        .replace("@@NATOMS@@", str(n_atoms))
        .replace("@@NPROCS@@", str(nprocs))
        .replace("@@WALLTIME@@", walltime)
        .replace("@@MODE@@", mode)
        .replace("@@CUTOFF@@", str(IMAG_CUTOFF))
        .replace("@@XTB_TRIES@@", str(XTB_MAX_TRIES))
        .replace("@@DFT_TRIES@@", str(DFT_MAX_TRIES))
        .replace("@@AMPL@@", str(AMPL))
    )

    if "@@" in run_script:
        raise ValueError(f"unreplaced @@ token in run.sh for {key}")

    file_sh.write_text(run_script, encoding="utf-8", newline="\n")


def main():
    """List the reactions from input, then build one job per molecule.

    With no flags, data/smiles_raw.csv is split in two:
    - rows with a product are training rows
    - rows with an empty product cell are predictions.
    With --train and/or --predict:
    - the named file supplies that half and the other half is written empty,
    so each run defines the whole active campaign rather than adding to the previous one.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--train")
    parser.add_argument("--predict")
    args = parser.parse_args()

    # both reaction dataframes (df_train and df_predict) are always generated (initially empty)
    # then training rxns get added to df_train (if any) and prediction rxns get added to df_predict
    df_train = pd.DataFrame(columns=["id_data", "smiles_sm", "smiles_pdt"])
    df_predict = pd.DataFrame(columns=["id_data", "smiles_sm"])
    if args.train is None and args.predict is None:  # no flags: use the default raw csv
        df_raw = pd.read_csv(SMILES_RAW)
        # default csv is automatically split into train and predict,
        # allowing you to append substrates for prediction to the bottom of the file
        has_pdt = df_raw["smiles_pdt"].notna()
        df_train_raw = df_raw[has_pdt].copy()
        df_predict_raw = df_raw[~has_pdt].copy()
        df_train = canon_rxns(df_train_raw, pdts=True)
        df_predict = canon_rxns(df_predict_raw, pdts=False)
    else:
        if args.train is not None:  # --train: use the selected train csv
            df_raw = pd.read_csv(args.train)
            df_train = canon_rxns(df_raw, pdts=True)
        if args.predict is not None:  # --predict: use the selected predict csv
            df_raw = pd.read_csv(args.predict)
            df_predict = canon_rxns(df_raw, pdts=False)

    ids_data = pd.concat([df_train["id_data"], df_predict["id_data"]])
    if ids_data.duplicated().any():
        raise ValueError("duplicate id_data in reaction tables")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(OUTDIR / "rxns_train.csv", index=False, lineterminator="\n")
    df_predict.to_csv(OUTDIR / "rxns_predict.csv", index=False, lineterminator="\n")
    dfs = [df_train, df_predict]

    # prepared tree is rebuilt from scratch each run to match the current campaign
    # finished calculations live in output/jobs/ and are unaffected
    if PREPDIR.exists():
        shutil.rmtree(PREPDIR)
    PREPDIR.mkdir(parents=True)

    template = SH_TEMPLATE.read_text(encoding="utf-8")
    shutil.copyfile(RUN_JOB, OUTDIR / "run_job.py")

    # one job per distinct molecule
    # seen remembers the canonical SMILES of each molecule, so duplicate jobs are not submitted
    seen, rows = set(), []

    for df in dfs:
        for smiles in df["smiles_sm"]:
            smiles_frags = str(smiles).split(".")

            for frag in smiles_frags:
                if frag in seen:
                    continue

                seen.add(frag)
                mol = Chem.MolFromSmiles(frag)

                key = Chem.MolToInchiKey(mol)  # Convert a molecule to InChIKey, a unique alphanumeric key which names the molecule's job directory
                if not key:
                    raise ValueError(f"failed to generate InChIKey: {Chem.MolToSmiles(mol)!r}")

                # Use seed geometry if available, otherwise embed from SMILES.
                file_seed = SEEDDIR / f"{key}.xyz"
                if file_seed.is_file():
                    mol_h = read_seed(mol, file_seed)
                else:
                    mol_h = embed_seed(mol)

                charge = Chem.GetFormalCharge(mol)
                n_atoms = mol_h.GetNumAtoms()

                # Cores, walltime, and mode are chosen by molecule size. Adjust for another system if desired.
                if n_atoms >= BIG_ATOMS:
                    nprocs = 4
                    walltime = "0-03:00:00"
                    mode = "sp"
                elif n_atoms >= 60:
                    nprocs = 16
                    walltime = "0-16:00:00"
                    mode = "opt"
                else:
                    nprocs = 8
                    walltime = "0-10:00:00"
                    mode = "opt"

                job_dir = PREPDIR / key
                job_dir.mkdir(parents=True, exist_ok=True)

                write_job_files(job_dir, key, mol_h, frag, charge, n_atoms, nprocs, walltime, mode, template)

                rows.append(
                    dict(
                        job=key,
                        smiles=frag,
                        charge=charge,
                        n_atoms=n_atoms,
                        nprocs=nprocs,
                        walltime=walltime,
                        mode=mode,
                        geom_level="r2SCAN-3c" if mode == "opt" else "GFN2-xTB"
                    )
                )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(PREPDIR / "manifest.csv", index=False, lineterminator="\n")

    print(f"{len(manifest)} job(s) written to {PREPDIR}")


if __name__ == "__main__":
    main()