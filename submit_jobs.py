"""
Stage 2/4: submit job files to Slurm to run calculations for each molecule

reads   output/prepared/manifest.csv
        output/prepared/<InChIKey>/
writes  output/jobs/<InChIKey>/
        output/jobs/submission_log.csv
        output/jobs/run_job.py

written for one Slurm configuration and kept isolated from the rest of the pipeline
this script can be replaced with an equivalent submission approach as desired
as long as job outputs end up in output/jobs/
"""

import argparse
import subprocess
from pathlib import Path
import shutil
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "output"
PREPDIR = OUTDIR / "prepared"
JOBDIR = OUTDIR / "jobs"
BATCH_SIZE = 60  # default size of batch for --batch

def main():
    """Copy each selected molecule into output/jobs/ and sbatch its run.sh."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int)
    parser.add_argument("--job")
    args = parser.parse_args()

    file_manifest = PREPDIR / "manifest.csv"
    file_log = JOBDIR / "submission_log.csv"

    df = pd.read_csv(file_manifest)

    JOBDIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(OUTDIR / "run_job.py", JOBDIR / "run_job.py")

    # if there is a cap to the number of jobs you can queue,
    # use --batch 1 to submit the first 60 jobs
    # use --batch 2 to submit the next 60 jobs, etc.
    if args.job is not None:
        selected = df[df["job"] == args.job]
    elif args.batch is not None:
        start = (args.batch - 1) * BATCH_SIZE
        stop = start + BATCH_SIZE
        selected = df.iloc[start:stop]
    else:
        selected = df

    if file_log.is_file():
        log = pd.read_csv(file_log)
        submitted = set(log["job"])
    else:
        submitted = set()

    for job in selected["job"]:
        prep_dir = PREPDIR / job
        job_dir = JOBDIR / job

        # the log records that a job was submitted, not that it succeeded
        # so a job that was submitted and then failed is skipped by normal reruns
        # use --job to resubmit a particular failed job
        if job in submitted and args.job is None:
            continue

        # job directory is rebuilt from the prepared copy if it's not in the log
        if job_dir.exists():
            shutil.rmtree(job_dir)
        shutil.copytree(prep_dir, job_dir)

        # --parsable makes sbatch print the job id into the log
        result = subprocess.run(["sbatch", "--parsable", "run.sh"], cwd=job_dir, stdout=subprocess.PIPE, text=True, check=True)

        id_slurm = result.stdout.strip().split(";", 1)[0]
        new_row = pd.DataFrame([{"job": job, "id_slurm": id_slurm}])

        if file_log.is_file():
            new_row.to_csv(file_log, mode="a", header=False, index=False, lineterminator="\n")
        else:
            new_row.to_csv(file_log, index=False, lineterminator="\n")

        print(f"submitted  {job} -> {id_slurm}")


if __name__ == "__main__":
    main()