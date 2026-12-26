#!/usr/bin/env bash
# Run on a compute node. Keep all generated models in a new directory.
set -euo pipefail
if [ "$#" -lt 5 ] || [ "$#" -gt 8 ];then
  echo 'usage: run_small.sh /path/mlp-sus2 train.cfg new_dir B|VO2 mode [seed [steps [width]]]' >&2
  exit 2
fi
bin=$(realpath "$1")
train=$(realpath "$2")
out="$3"
case "$4" in
  B) elements=B; cutoff=6.0 ;;
  VO2) elements=O,V; cutoff=6.5 ;;
  *) echo 'expected B or VO2' >&2; exit 2 ;;
esac
mode=$5
seed=${6:-1}
steps=${7:-400}
width=${8:-4}
[[ -x "$bin" && -s "$train" && "$seed" =~ ^[0-9]+$ && "$steps" =~ ^[1-9][0-9]*$ && "$width" =~ ^[1-9][0-9]*$ ]]
mkdir -- "$out"
cd "$out"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_DYNAMIC=FALSE
common=(--elements="$elements" --scaling-init=element-radii --l-max=3 --k-max="$width" --cutoff="$cutoff" --min-dist=1.5 --scaling=0.05 --scaling-map=LK --radial-basis-size=10 --radial-basis-type=RBChebyshev_sss_asym --effect-radial-layout=mix-basis --readout-mode=shared --two-layer-gate --two-layer-gate-mode=mu-scalar-full --two-layer-gate-radial-mode=shared-radial --two-layer-gate-k-rank=2 --two-layer-gate-body-order=4 --two-layer-gate-factor-pruning=q-total --outer-k-rank="$width" --body-order=6 --sh-factor-pruning=same-k --body-l-max=3,3,3,2,1)
direction=(--directional-limits=3,3,3 --directional-channels=cross)
weights=(--energy-weight=1 --force-weight=0.1 --stress-weight=0.01 --weighting=vibrations --force-loss=l2 --radial-smooth=1e-6 --radial-smooth-grid=128 --gate-x-l2=1e-4 --std-weight=0 --stdd-weight=0 --scalar-head-l2=0 --gate-full-l2=0)
settings=(--freeze-radial-shifts=true --skip-preinit --no-do-lin --optimizer=bfgs --optimizer-line-search=wolfe --optimizer-conv-tol=0 --radial-parameterization=weight-norm --bfgs-coordinate-normalization=efs-head --curr-pot-name=current.sus2 --best-pot-name=best.sus2 --trained-pot-name=trained.sus2 --optimizer-trace-file=trace.csv)
export I_MPI_PIN=1 I_MPI_PIN_RESPECT_CPUSET=1 MLIP_CACHE_NEIGHBORHOODS=1 SUS2_SH_SITE_DER_CACHE=1 SUS2_SH_ACCUM_SKIP_SITE_DERS=1
export SUS2_SH_PRODUCT_HVT_REVERSE=1 SUS2_SH_EFFECT_PARAM_FAST=1 SUS2_SH_LINEAR_GATE_ADJOINT_FAST=1 SUS2_SH_LINEAR_FLAT_DERS=1

if [[ "$mode" != ref ]];then direction+=(--effect-lab="$mode");fi
"$bin" init-sh start.sus2 "${common[@]}" "${direction[@]}" >initialize.log
cmd=("$bin" train start.sus2 "$train" --init-params=random --init-random-seed="$seed" "${weights[@]}" "${settings[@]}" --max-iter="$steps")
if [[ -n "${LSB_DJOB_HOSTFILE:-}" && "${LSB_DJOB_NUMPROC:-1}" -gt 1 ]];then
  cmd=(mpiexec.hydra -machinefile "$LSB_DJOB_HOSTFILE" -np "$LSB_DJOB_NUMPROC" "${cmd[@]}")
fi
printf '%q ' "${cmd[@]}" > command.txt
printf '\n' >> command.txt
"${cmd[@]}" >train.log 2>&1 || { tail -20 train.log; exit 1; }
test -s trained.sus2
tail -1 trace.csv
