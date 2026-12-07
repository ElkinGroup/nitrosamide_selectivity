# Nitrosamide Site-Selectivity

Code and data accompanying **Site-Selective Insertion of Amino Acids into Amide Bonds** **[DOI]** for predicting site-selectivity of amide *N*-nitrosation. The dataset and computational methods are described in the Supporting Information.

## Files

| File | Description | Reads | Writes |
| --- | --- | --- | --- |
| `prepare_jobs.py` | Canonicalize reactions and build calculation inputs | `data/smiles_raw.csv`, `data/seeds/<INCHIKEY>.xyz` | `output/rxns_train.csv`, `output/rxns_predict.csv`, `output/prepared/manifest.csv`, `output/prepared/<job>/` |
| `submit_jobs.py` | Stage and submit jobs to Slurm | `output/prepared/` | `output/jobs/`, `output/jobs/submission_log.csv` |
| `extract_descriptors.py` | Validate geometries and compute descriptors | `output/prepared/manifest.csv`, `output/jobs/<job>/` | `output/descriptors.csv` |
| `model_selectivity.py` | Compare models, fit the final one, predict | `output/descriptors.csv`, `output/rxns_train.csv`, `output/rxns_predict.csv` | `output/sweep.csv`, `output/model.json`, `output/predictions.csv` |

`run_job.py` is invoked by the generated `run.sh` rather than run directly. `prepare_jobs.py` writes a copy of `run.sh` for each molecule and a copy of `run_job.py` into `output/`, which `submit_jobs.py` places beside the job directories; each `run.sh` invokes it to run xTB and ORCA within the job and leave `final.xyz` and `job.out` in that molecule's directory. Executable paths, modules, partition, and memory settings are configured in `run.sh`; see [Job setup](#job-setup).

Included in this repository: `data/smiles_raw.csv`, the reaction dataset, and `data/smiles_custom.csv`, an empty copy of it for your own reactions; `data/seeds/`, a folder containing supplied initial geometries for specific molecules; `output/descriptors.csv`, `output/rxns_train.csv`, `output/rxns_predict.csv` and `output/model.json`, which let `model_selectivity.py` run without repeating the molecular calculations; `output/sweep.csv`, the 156-model comparison; and `data/optimized/`, a folder containing optimized geometries for each substrate in the dataset for reference (not used by the model).

## Installation

The documented software versions are Python 3.11, RDKit 2026.09.1, scikit-learn 1.9.1, Morfeus 0.8.0, xTB 6.7.1, and ORCA 6.0.1. NumPy and pandas are also required.

```bash
conda create -n nitrosamides -c conda-forge python=3.11 rdkit=2026.09.1 scikit-learn=1.9.1 morfeus-ml=0.8.0 numpy pandas
conda activate nitrosamides
```

This environment is needed for the four analysis scripts. The molecular calculations additionally require xTB and ORCA, installed separately with an MPI installation compatible with the ORCA build. The worker that runs inside each job uses only the Python standard library, so this environment is not needed on the compute nodes.

## Job setup

`prepare_jobs.py` copies `run.sh` once per molecule, substituting the `@@...@@` tokens, so leave those in place. Two blocks in the file are marked cluster-specific:

- `#SBATCH -p <partition>` must be set to a real partition. It is not an `@@` token and is not checked during preparation, so an unedited value fails at submission. `--mem-per-cpu` can be adjusted alongside it.
- The software block loads `openmpi/4.1.4` and expects xTB and ORCA under `$HOME/Software`. Both paths are read from the environment first, so `XTB=... ORCADIR=...` redirects them without editing the file; the module line and the MPI environment it builds will need to match your system.

Retry limits and the imaginary-frequency tolerance are defined at the top of `prepare_jobs.py` and passed through to `run_job.py`.

Slurm is not required: see [Run calculations without the submission script](#run-calculations-without-the-submission-script) to run the jobs by any other means.

## Input data

The default input is `data/smiles_raw.csv`, the dataset of 53 reactions used in this work:

```csv
id_data,smiles_sm,smiles_pdt
```

The columns are `id_data`, which uniquely identifies the reaction, `smiles_sm`, which contains the SMILES of the substrate(s), and `smiles_pdt`, which contains the SMILES of the selectively *N*-nitrosated product(s). For intermolecular competitions, `smiles_sm` lists the competing substrates separated by periods, and `smiles_pdt` repeats them with only the nitrosated fragment changed.

`data/smiles_custom.csv` is provided as an empty table with the same header. Copy it under any name to supply your own reactions: fill every column for training, or leave `smiles_pdt` blank for prediction.

A number of substrates contain axial and/or planar chiral stereogenic elements not encoded in SMILES, so `data/seeds/<INCHIKEY>.xyz` supplies their initial geometries directly.

## Usage

### Reproduce the model from the descriptor table

The descriptor and reaction tables are deposited, so the modelling result can be reproduced directly, with no cluster, xTB, or ORCA installation:

```bash
python model_selectivity.py
```

This reads `output/descriptors.csv`, `output/rxns_train.csv`, and `output/rxns_predict.csv`, and rewrites `output/sweep.csv` and `output/model.json` to reproduce the deposited versions.

A successful run ranks `vbur_N` + `qN_loew` first of 156 descriptor pairs, at 50 of 53 reactions correct both on the training set and under leave-one-reaction-out, with [raw coefficients](#the-fitted-model) −26.326 and −36.668.

### Recompute the descriptors from SMILES

Prepare and submit calculations using the default reaction table:

```bash
python prepare_jobs.py
python submit_jobs.py
```

`prepare_jobs.py` canonicalizes the SMILES, splits the table into training and prediction reactions, and lists every unique molecule in `output/prepared/manifest.csv`, giving each a job directory named by InChIKey that holds a starting geometry, the ORCA input, and a copy of `run.sh`.

`submit_jobs.py` copies each prepared directory into `output/jobs/` and submits its `run.sh` with `sbatch`, recording the job name and Slurm id in `submission_log.csv` and skipping anything already listed there.

After calculations have finished, extract descriptors, evaluate descriptor pairs, and fit the final model:

```bash
python extract_descriptors.py
python model_selectivity.py
```

`extract_descriptors.py` reads each molecule's final geometry and ORCA output, then writes `output/descriptors.csv`, a descriptor table with one amide site per row.

`model_selectivity.py` first runs the descriptor sweep, evaluating single-descriptor rules and descriptor pairs by training and LOO accuracy. Then `model_selectivity.py` fits the predefined `vbur_N` + `qN_loew` pair and writes it to `model.json`, printing the coefficients, the score equation in raw descriptor units, and the training and LOO accuracies.

### Predict new substrates

To predict new substrates alongside the published set, append rows to `data/smiles_raw.csv` with `id_data` and `smiles_sm` filled and `smiles_pdt` left empty, using the columns described under [Input data](#input-data), then run the pipeline with no flags:

```bash
python prepare_jobs.py
python submit_jobs.py
```

Once the added molecules have finished calculating:

```bash
python extract_descriptors.py
python model_selectivity.py
```

Predictions are written to `output/predictions.csv`: the prediction reaction table plus a `smiles_pdt_pred` column containing the SMILES of the predicted *N*-nitrosated product(s).

### Use custom training and/or prediction data

Specify either or both input files:

```bash
python prepare_jobs.py --train data/FILENAME1.csv --predict data/FILENAME2.csv
```

Both files use the columns described under [Input data](#input-data), and `data/smiles_custom.csv` can be copied as a starting point. A table passed to `--train` must have a product in `smiles_pdt` for every row, while one passed to `--predict` needs only `id_data` and `smiles_sm`. Each run defines the complete active campaign, so supplying only one of the two writes an empty table for the other. These steps rebuild the derived tables for your own campaign: `output/rxns_train.csv` and `output/rxns_predict.csv` are replaced immediately, and `output/descriptors.csv` once `extract_descriptors.py` runs. The deposited versions can be restored from this repository.

Then submit calculations and extract descriptors as under [Recompute the descriptors from SMILES](#recompute-the-descriptors-from-smiles), and apply the saved model to the prediction reactions:

```bash
python model_selectivity.py --predict
```

This writes `output/predictions.csv`, described under [Outputs](#outputs).

To re-evaluate the descriptor pool and refit the model on your own training table instead:

```bash
python model_selectivity.py --sweep --fit
```

`--sweep` rewrites `output/sweep.csv`, and `--fit` replaces `output/model.json` with a model fitted to the currently active training table.

### Submit selected jobs

If a job failed, resubmit it by name:

```bash
python submit_jobs.py --job INCHIKEY
```

Replace `INCHIKEY` with the manifest job identifier.

A bare `submit_jobs.py` submits the whole manifest at once. If there is a cap on the number of jobs that can be queued, submit them in blocks of 60 instead:

```bash
python submit_jobs.py --batch N
```

`--batch 1` selects manifest entries 1–60, `--batch 2` entries 61–120, `--batch 3` entries 121–180, and so on, skipping previously submitted jobs.

Any selected molecule not listed in `output/jobs/submission_log.csv` has its existing calculation directory replaced before submission — this applies to ordinary runs, not only to `--job`. The log records submission rather than completion, so keep it intact.

### Run calculations without the submission script

`submit_jobs.py` is written for one Slurm setup and is isolated from the rest of the pipeline so it can be replaced. After preparation, copy the molecular directories from `output/prepared/` into `output/jobs/` and place `output/run_job.py` at `output/jobs/run_job.py`. Each generated `run.sh` calls `python3 ../run_job.py`, so `run_job.py` must sit one directory above the job directories. Submit or run each job yourself from its molecular directory. Without Slurm, adapt the generated `run.sh` for your machine, including its module commands, executable paths, and processor settings, then run it with `bash run.sh`. Keep the directory layout so descriptor extraction can find the completed calculations.

## Outputs

Everything the scripts produce is written under `output/`:

| File | Contents |
| --- | --- |
| `rxns_train.csv`, `rxns_predict.csv` | The canonicalized reaction tables for the active campaign |
| `prepared/manifest.csv` | One row per molecule: job identifier, canonical SMILES, charge, atom count, and the calculation settings used |
| `prepared/<job>/`, `jobs/<job>/` | Calculation inputs, and the calculations themselves |
| `descriptors.csv` | One row per amide site: Vbur, Sterimol, Löwdin, Mulliken, and Hirshfeld charges, and Mayer bond orders |
| `sweep.csv` | Every descriptor pair evaluated, with its fitted weights and training and LOO accuracy |
| `model.json` | The fitted model, described below |
| `predictions.csv` | The prediction reactions with a `smiles_pdt_pred` column, containing the SMILES of the predicted *N*-nitrosated product(s) |

### The fitted model

Each candidate amide is scored from its fraction buried volume (`vbur_N`) and nitrogen Löwdin charge (`qN_loew`), and the highest-scoring site is the predicted site of *N*-nitrosation. `output/model.json` holds that model:

| Key | Contents |
| --- | --- |
| `descriptors` | Descriptor names |
| `weights` | Coefficients for standardized descriptors |
| `scale` | Standard deviation used for each descriptor |
| `weights_eff` | `weights / scale` — coefficients for raw descriptors |
| `regular_C` | Inverse L2 regularization strength used in the fit |
| `n_reactions`, `n_sites` | Size of the training set the model was fitted on |

## Authors

Alexander F. Müller,‡ Katie Pelham,‡ Jonathan Edward, and Masha Elkin\*

Department of Chemistry, Massachusetts Institute of Technology, Cambridge, Massachusetts 02139, United States

‡ These authors contributed equally.<br>
\* Corresponding author.

## Citation

Please cite **[manuscript citation and DOI]** when using the data or code.
