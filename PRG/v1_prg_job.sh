#!/bin/bash
# run parses any --option in its job command as its own, so the PRG options are positional here:
#   v1_prg_job.sh <run_dir> [binning=f0.1] [window_bins=1000] [overwrite]
# binning is f<fraction of the mean ISI> (adaptive) or bin<ms> (fixed), e.g. f0.1, bin50.
# Submit from ~/V1_GLIF_model/PRG with neuro_tf221 active:
#   run -t 120 -c 16 -m 48 -o prg.log -e prg.err bash v1_prg_job.sh results/prg_20261113_151317 bin50
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
binning="${2:-f0.1}"
case "$binning" in
    bin*) bin_args=(--bin-ms "${binning#bin}") ;;
    f*)   bin_args=(--f "${binning#f}") ;;
    *)    echo "binning must be f<fraction> or bin<ms>, got $binning" >&2; exit 1 ;;
esac
extra=(); [ "$4" = overwrite ] && extra=(--overwrite)
python3 -u v1_prg_subsamples.py "$1" --n-jobs 16 "${bin_args[@]}" --window-bins "${3:-1000}" "${extra[@]}"
