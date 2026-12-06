#!/bin/bash
#SBATCH --job-name=case57-pdl
#SBATCH --qos=embers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-case57-%j.out

set -euo pipefail
: "${PACE_ACCOUNT:?Set PACE_ACCOUNT and pass --account=\"$PACE_ACCOUNT\" to sbatch}"
job_qos="${SLURM_JOB_QOS:-$(squeue -h -j "$SLURM_JOB_ID" -o %q)}"
[[ "$job_qos" == embers ]] || { echo 'This job requires the free embers QOS.' >&2; exit 1; }
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
command -v julia >/dev/null || { echo 'Load Julia 1.10 or newer before submitting.' >&2; exit 1; }
export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export JULIA_NUM_PRECOMPILE_TASKS=2
export L2OALM_CUDA=1
export PDL_OUTPUT_DIR="${PDL_OUTPUT_DIR:-$PWD/examples/acopf/outputs/case57-$SLURM_JOB_ID}"
# Package setup and training both run on the allocated compute node.
srun julia --project=examples/acopf examples/acopf/setup.jl
srun julia --project=examples/acopf examples/acopf/case57.jl --reproduce
