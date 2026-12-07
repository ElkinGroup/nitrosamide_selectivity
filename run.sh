#!/bin/bash
#SBATCH -J @@KEY@@
#SBATCH -n @@NPROCS@@
#SBATCH -N 1

# Cluster-specific SLURM settings; adjust for another system. <partition> MUST be replaced with a valid name.
#SBATCH -t @@WALLTIME@@
#SBATCH -p <partition>
#SBATCH --mem-per-cpu=4000
#SBATCH -o %x_%j.txt

set -euo pipefail

# Cluster-specific software environment; adjust paths/modules as needed.
XTB="${XTB:-$HOME/Software/xtb-dist/bin/xtb}"
ORCADIR="${ORCADIR:-$HOME/Software/orca_6_0_1_linux_x86-64_shared_openmpi416}"
ORCA="$ORCADIR/orca"

module load openmpi/4.1.4
MPIROOT=$(dirname "$(dirname "$(readlink -f "$(which mpirun)")")")
export PATH="$ORCADIR:$PATH"
export LD_LIBRARY_PATH="$MPIROOT/lib:$MPIROOT/lib64:$ORCADIR/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export OMP_STACKSIZE=4G

# calls run_job.py to run the jobs
python3 ../run_job.py \
    --xtb "$XTB" \
    --orca "$ORCA" \
    --orcadir "$ORCADIR" \
    --charge @@CHARGE@@ \
    --atoms @@NATOMS@@ \
    --mode @@MODE@@ \
    --xtb-tries @@XTB_TRIES@@ \
    --cutoff @@CUTOFF@@ \
    --dft-tries @@DFT_TRIES@@ \
    --ampl @@AMPL@@