"""
Stage 4/4: fit the site-selectivity model and apply it

reads   output/descriptors.csv
        output/rxns_train.csv
        output/rxns_predict.csv
writes  output/sweep.csv
        output/model.json
        output/predictions.csv

this script has three modes which can be run with the following flags:
    --sweep     score every single-descriptor rule and every two-descriptor pair
    --fit       fit the reported pair and write model.json
    --predict   apply the saved model to reactions without product
    no flags    run sweep, then fit, then predict, wherever applicable

Example:
python model_selectivity.py --sweep --predict
will run sweep and predict without changing the model saved in model.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "output"

PATT = Chem.MolFromSmarts("O=[CX3][NX3;!H0]")
REGULAR_C = 1.0  # standard regularisation for fitting

# listing descriptors considered for sweep, and the default descriptor pair for fit and predict
STERIC = ["vbur_N", "vbur_C", "vbur_O", "L_NH_min", "L_NH_max", "B1_NH_min", "B1_NH_max", "B5_NH_min", "B5_NH_max", "L_CO", "B1_CO", "B5_CO"]
ELEC = ["qN_loew", "qC_loew", "qO_loew", "qN_mull", "qC_mull", "qO_mull", "qN_hirsh", "qC_hirsh", "qO_hirsh", "mayer_CO", "mayer_CN", "mayer_NH_min", "mayer_NH_max"]
FIT = ["vbur_N", "qN_loew"]

def nitrosate(smiles, i_n):
    """Convert candidate amide to nitrosamide and return canonical SMILES.
    This is used to match the expected product with the provided input product."""
    mol_rw = Chem.RWMol(Chem.MolFromSmiles(smiles))
    i_n_no = mol_rw.AddAtom(Chem.Atom(7))
    i_o_no = mol_rw.AddAtom(Chem.Atom(8))
    mol_rw.AddBond(i_n, i_n_no, Chem.BondType.SINGLE)
    mol_rw.AddBond(i_n_no, i_o_no, Chem.BondType.DOUBLE)
    pdt = mol_rw.GetMol()
    Chem.SanitizeMol(pdt)
    return Chem.MolToSmiles(pdt)


def find_winner(smiles_sm, smiles_pdt):
    """Find the amide site (winner) in the SM that gets nitrosated in the product."""
    frags = str(smiles_sm).split(".")
    pdt_frags = str(smiles_pdt).split(".")
    winners = []
    for i_frag, frag in enumerate(frags):
        mol = Chem.MolFromSmiles(frag)
        for i_o, i_c, i_n in mol.GetSubstructMatches(PATT):
            candidate = frags[:i_frag] + [nitrosate(frag, i_n)] + frags[i_frag + 1:]
            if sorted(candidate) == pdt_frags:
                winners.append((frag, i_o, i_c, i_n))
    if len(winners) != 1:
        raise ValueError(f"{smiles_sm!r}: {len(winners)} amides get nitrosated in product, expected 1")
    return winners[0]


def build_frame(sites, rxns, train):
    """Join descriptors to reactions, one row per candidate amide site.
    Since the same molecule may appear in multiple reactions, identical candidate amides may appear in multiple rows"""
    groups = {}
    for smiles, group in sites.groupby("smiles", sort=False):
        groups[smiles] = group
    rows = []
    for rxn in rxns.itertuples():
        id_rxn = rxn.id_data
        frags = str(rxn.smiles_sm).split(".")
        if train:
            winner = find_winner(rxn.smiles_sm, rxn.smiles_pdt)
        else:
            winner = None
        for frag in frags:
            if frag not in groups:
                raise ValueError(f"reaction {id_rxn}: no descriptors found for {frag!r}")
            for _, site in groups[frag].iterrows():  # for every candidate amide in a reaction, append their descriptors
                i_O = int(site["idx_O"])
                i_C = int(site["idx_C"])
                i_N = int(site["idx_N"])
                if (frag, i_O, i_C, i_N) == winner:
                    is_winner = True
                else:
                    is_winner = False

                row = dict(
                    id_data=id_rxn,
                    smiles=frag,
                    job=site["job"],
                    idx_O=i_O,
                    idx_C=i_C,
                    idx_N=i_N,
                    is_winner=is_winner
                )

                for descriptor in STERIC + ELEC:
                    row[descriptor] = float(site[descriptor])
                rows.append(row)
    return pd.DataFrame(rows)


def fit_pairwise(data, feats):
    """Fit Bradley-Terry pairwise logistic regression to (winner,loser) pairs"""
    data = data.reset_index(drop=True)

    # raw descriptor values (X) are scaled according to their mean and standard deviation to get standardised descriptor values (Z)
    X = data[feats].to_numpy(float)
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)

    # obtain the differences in standardised descriptors for each winner-loser pair
    differences = []
    for id_rxn, group in data.groupby("id_data", sort=False):
        idx_winner = group.index[group["is_winner"]]
        if len(idx_winner) == 1:
            idx_winner = idx_winner[0]
        else:
            raise ValueError(f"reaction {id_rxn}: {len(idx_winner)} winners, expected 1")
        for idx_loser in group.index[~group["is_winner"]]:
            differences.append(Z[idx_winner] - Z[idx_loser])
    Z_delta = np.array(differences)  # array of descriptor differences for each winner-loser pair
    Z_pair = np.concatenate([Z_delta, -Z_delta])  # array of descriptor differences for each winner-loser and loser-winner pair
    y_pair = np.concatenate([np.ones(len(Z_delta)), np.zeros(len(Z_delta))])  # array of targets (1 for winner-loser, and 0 for loser-winner)

    # fit the logistic regression
    model = LogisticRegression(fit_intercept=False, max_iter=2000, C=REGULAR_C)
    model.fit(Z_pair, y_pair)
    weights = model.coef_.ravel()
    scale = scaler.scale_

    return weights, scale


# the following four helper functions are used to evaluate accuracies of single-descriptor rules and two-descriptor models

def score_sites(data, weights, scale, feats):
    """Score each amide site using raw descriptors and the fitted model"""
    X = data[feats].to_numpy(float)
    weights_eff = (weights / scale)
    return X @ weights_eff


def top1acc_score(data, scores):
    """Fraction of reactions whose predicted (highest-scoring) site is the winner."""
    data_scored = data.copy()
    data_scored["score"] = scores
    scores_by_rxn = data_scored.groupby("id_data", sort=False)["score"]
    idx_predicted = scores_by_rxn.idxmax()
    is_correct = data_scored.loc[idx_predicted, "is_winner"]
    return float(is_correct.mean())


def top1acc_single(data, descriptor, direction):
    """Top-1 accuracy of a single-descriptor rule."""
    hits = 0
    fails = []
    for id_rxn, group in data.groupby("id_data", sort=False):
        if direction == "min":
            predicted = group[descriptor].idxmin()
        else:
            predicted = group[descriptor].idxmax()
        if group.loc[predicted, "is_winner"]:
            hits += 1
        else:
            fails.append(id_rxn)
    total = data["id_data"].nunique()
    return hits, total, fails


def top1acc_loo(data, feats):
    """Leave-one-reaction-out top-1 accuracy."""
    hits = 0
    ids_rxn = data["id_data"].unique()
    for id_rxn in ids_rxn:
        train = data[data["id_data"] != id_rxn]
        test = data[data["id_data"] == id_rxn]
        weights, scale = fit_pairwise(train, feats)
        scores = score_sites(test, weights, scale, feats)
        if top1acc_score(test, scores) == 1:
            hits += 1
    return hits / len(ids_rxn)


# the next three functions encode the three modes (sweep, fit, predict) respectively

def run_sweep(sites, rxns):
    """Sweep through all single-descriptor rules and all two-descriptor models and evaluate them"""
    data = build_frame(sites, rxns, train=True)

    print("\nSingle-descriptor rules")

    for descriptor in STERIC + ELEC:
        hits_min, total, _ = top1acc_single(data, descriptor, "min")
        hits_max, _, _ = top1acc_single(data, descriptor, "max")

        print(f"{descriptor} min {hits_min / total:.1%}   max {hits_max / total:.1%}")

    rows = []

    for steric in STERIC:
        for electronic in ELEC:
            feats = [steric, electronic]
            weights, scale = fit_pairwise(data, feats)

            scores_train = score_sites(data, weights, scale, feats)
            acc_train = top1acc_score(data, scores_train)
            acc_loo = top1acc_loo(data, feats)

            rows.append(
                dict(
                    steric=steric,
                    electronic=electronic,
                    train=round(100 * acc_train, 1),
                    loo=round(100 * acc_loo, 1),
                    weight_steric=round(float(weights[0]), 4),
                    weight_elec=round(float(weights[1]), 4),
                )
            )

    results = pd.DataFrame(rows)
    results = results.sort_values(["loo", "train"], ascending=False)
    sweep_file = OUTDIR / "sweep.csv"
    results.to_csv(sweep_file, index=False, lineterminator="\n")

    print(f"\nEvaluated ({len(results)} models)")
    print(results.head(15).to_string(index=False))
    print(f"\nwritten to {sweep_file}")


def run_fit(sites, rxns):
    """
    fit the two-descriptor model and saves it to model.json
    prints
    - coefficients for standardised descriptors
    - score equation for raw descriptors
    - training and LOO accuracy
    """
    data = build_frame(sites, rxns, train=True)
    n_rxns = data["id_data"].nunique()
    weights, scale = fit_pairwise(data, FIT)
    weights_eff = weights / scale
    scores_train = score_sites(data, weights, scale, FIT)
    acc_train = top1acc_score(data, scores_train)
    acc_loo = top1acc_loo(data, FIT)
    print(f"\nmodel: {FIT[0]} + {FIT[1]}")
    for descriptor, coefficient in zip(FIT, weights):
        print(f"{descriptor}: {coefficient:+.3f}")
    terms = []
    for descriptor, coefficient in zip(FIT, weights_eff):
        terms.append(f"{coefficient:+.3f}*{descriptor}")
    equation = " ".join(terms)
    print(f"score = {equation}")
    print(f"train: {acc_train:.1%}")
    print(f"leave-one-reaction-out: {acc_loo:.1%}")
    saved = dict(
        descriptors=FIT,
        weights=[float(value) for value in weights],
        scale=[float(value) for value in scale],
        weights_eff=[float(value) for value in weights_eff],
        regular_C=REGULAR_C,
        n_reactions=int(n_rxns),
        n_sites=int(len(data)),
    )
    model_file = OUTDIR / "model.json"
    model_file.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"model written to {model_file}")


def run_predict(sites, rxns):
    """apply the model saved in model.json and write predicted nitrosated product(s)."""
    model_file = OUTDIR / "model.json"
    model = json.loads(model_file.read_text(encoding="utf-8"))
    feats = model["descriptors"]
    weights = np.array(model["weights"], dtype=float)
    scale = np.array(model["scale"], dtype=float)
    data = build_frame(sites, rxns, train=False)
    data["score"] = score_sites(data, weights, scale, feats)
    results = rxns.copy()
    results["smiles_pdt_pred"] = None

    for id_rxn, group in data.groupby("id_data", sort=False):
        group = group.sort_values("score", ascending=False)
        predicted = group.iloc[0]
        is_rxn_match = rxns["id_data"] == id_rxn
        rxn = rxns[is_rxn_match].iloc[0]
        frags = str(rxn["smiles_sm"]).split(".")
        i_frag = frags.index(predicted["smiles"])
        frags[i_frag] = nitrosate(predicted["smiles"], int(predicted["idx_N"]))
        smiles_pdt_pred = ".".join(sorted(frags))
        results.loc[is_rxn_match, "smiles_pdt_pred"] = smiles_pdt_pred

    predictions_file = OUTDIR / "predictions.csv"
    results.to_csv(predictions_file, index=False, lineterminator="\n")
    print(f"predictions written to {predictions_file}")


def main():
    """runs sweep, fit, and predict, whichever were flagged and are applicable"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--predict", action="store_true")
    args = parser.parse_args()

    sites = pd.read_csv(OUTDIR / "descriptors.csv")
    rxns_train = pd.read_csv(OUTDIR / "rxns_train.csv")
    rxns_predict = pd.read_csv(OUTDIR / "rxns_predict.csv")

    if not (args.sweep or args.fit or args.predict):  # no flags: runs sweep, then fit, then predict (as applicable)
        args.sweep = not rxns_train.empty
        args.fit = not rxns_train.empty
        args.predict = not rxns_predict.empty

    if args.sweep:  # --sweep: runs sweep of single-descriptor rules and two-descriptor models
        run_sweep(sites, rxns_train)
    if args.fit:  # --fit: fits the predefined descriptor pair (vbur_N,qN_loew) and writes to model.json
        run_fit(sites, rxns_train)
    if args.predict:  # --predict: predicts the outcome of selective nitrosation based on model.json
        run_predict(sites, rxns_predict)


if __name__ == "__main__":
    main()