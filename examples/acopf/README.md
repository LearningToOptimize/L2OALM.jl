# AC-OPF with PDL (smoke example)

This is a smoke example: it runs the whole pipeline on AC-OPF but is not a
benchmark and does not reproduce the AC-OPF results of the paper.

`train.jl` trains PDL proxies for a parametric AC optimal power flow (load
multipliers at every bus as parameters) built in ExaModels by `power.jl`, and
evaluates the batch with BatchNLPKernels kernels.

```sh
julia --project=examples/acopf -e 'using Pkg; Pkg.instantiate()'
julia --project=examples/acopf examples/acopf/train.jl pglib_opf_case14_ieee.m 10
```

For an NVIDIA GPU, `]add CUDA LuxCUDA` in this environment and run with
`L2OALM_CUDA=1`. The script uses `SigmoidBoundMap` (variable bounds hold by
construction) and `PHRAugmentation`.

The hyper-parameters are not tuned: with the defaults above a few outer
iterations exercise the full pipeline (kernels, losses, Algorithm 1), and the
constraint violations stay large. Reaching the accuracy of the paper needs many more inner steps per phase
(thousands rather than hundreds), a warm-up at a larger `ρ`, and problem-
specific output layers; see the design page of the documentation.

## Case57 PDL variant

`case57.jl` ports the reduced-space variant to `ALMFormulation`,
`PHRAugmentation`, `SigmoidBoundMap` and an example-specific `FixRefBus` map.
It uses the warm-up and dual-learning keywords of `L2OALM.train!`; equality
scaling and sample-mean violation reduction reuse the existing interfaces.
See the Theory page for all options, defaults, and deviations from the paper.

From the repository root, install the CPU example environment and run only
the small smoke profile locally:

```sh
julia --project=examples/acopf examples/acopf/setup.jl
julia --project=examples/acopf examples/acopf/case57.jl --smoke
```

The full profile trains on 5000 samples and evaluates **all 5000 independent
held-out samples** in chunks. It writes `config.toml`, `training.csv` and
`metrics.toml` (`max_eq`, `max_ineq`, `max_bound`, mean objective and run time)
under `PDL_OUTPUT_DIR`. Held-out loads do not select training rates or the
penalty schedule. The reproduction numbers will be added after that run;
the small smoke test does not establish them.

For PACE, load Julia 1.10 or newer, set `PACE_ACCOUNT` to an allocation
available to you, and submit from the repository root:

```sh
sbatch --qos=embers --account="${PACE_ACCOUNT:?Set PACE_ACCOUNT}" examples/acopf/case57.sbatch
```

The job explicitly selects the **embers** QOS, requests one GPU, and performs
package setup and training on the allocated compute node. Its runtime guard
rejects a QOS other than embers. The account comes from the environment; no
allocation identifier is stored in the files. Embers is
[free backfill](https://pace.gatech.edu/compute-and-storage-accounts-phoenix/)
and may preempt a run after its first hour; its wall-time limit is eight hours.
The Slurm output records the job identifier; the result directory also stores
the resolved configuration and copies of `Project.toml` and `Manifest.toml`
to record dependency versions.

A CPU checkpoint is saved atomically after warm-up and every outer iteration.
To resume after preemption, retain the run directory and resolved environment:

```sh
export PDL_OUTPUT_DIR=/path/to/the/previous/run
export PDL_RESUME=true
sbatch --qos=embers --account="${PACE_ACCOUNT:?Set PACE_ACCOUNT}" examples/acopf/case57.sbatch
```

The configuration must match; completed outer iterations and warm-up are not
repeated. Use the same Julia version and package manifest for deserialization.
