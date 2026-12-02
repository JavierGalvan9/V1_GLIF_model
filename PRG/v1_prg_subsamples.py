"""Adaptive-bin PRG (alpha, JSD) on subsamples of N_SUB neurons of a V1 GLIF gray-screen run.

Same per-window analysis as the mouse KC model (paper_figures/model_adaptive_measures.py):
bins of dt = f <ISI> (mean over the subsample's neurons with >= 2 spikes of each neuron's
mean ISI) or a fixed --bin-ms, windows of window_bins bins (the remainder is not used), silent neurons dropped
per window, ISI-shuffle surrogate (seed = row index). Only alpha and JSD are computed:
  jsd    last momentum-space step (top N / 2^(RG_STEPS-1) modes), as measures.jsd_from_gaussian
  jsd64  top 64 modes, as model_dahmen_jsd64.jsd_n_modes

Subsampling schemes (n_draws independent draws each, only neurons that spiked in the run):
  random        uniform over all recorded neurons
  proportional  stratified by pop_name, each population's share as in the recorded core
  layer         uniform within one layer (L1, L23, L4, L5, L6); a layer with fewer than
                N_SUB active neurons gets one row with n_windows = 0

Step 1 (once): spike times of all recorded neurons -> <run>/prg/spike_times.npz
Output: <run>/prg/prg_subsamples_n<N_SUB>_f<f>_wb<window_bins>.csv, one row per
(scheme, group, draw), and the chosen columns in the matching _selection.npz.

    python v1_prg_subsamples.py results/prg_20261113_151317 --n-jobs 16
"""
import os

# one BLAS thread per process; the cluster presets these, so setdefault is not enough
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.distance import jensenshannon  # noqa: E402

import prg  # noqa: E402
from v1data import LAYERS, labels, read_window  # noqa: E402

N_SUB = 1024
N_DRAWS = 10
F = 0.1
WINDOW_BINS = 1000
RG_STEPS = 6
R2_CUTOFF = 0.80
CLUSTER_SIZES = np.array([2**i for i in range(RG_STEPS)])
JSD_BINS = np.linspace(-10, 10, 200)
CHUNK = 2000  # ms per hdf5 read
SAMPLE_SIZE = 100  # bins per autocorrelation sample (z), as config.SAMPLE_SIZE
MEASURE_COLUMNS = ["alpha", "z", "beta", "one_minus_beta", "jsd", "jsd64", "n_active"]


# ==========================================
# 1. SPIKE TIMES
# ==========================================
def spike_times(run_dir):
    """(t, ptr, n_steps, bmtk_ids): neuron c's spike times (ms) are t[ptr[c]:ptr[c + 1]]."""
    cache = run_dir / "prg" / "spike_times.npz"
    if not cache.exists():
        with h5py.File(run_dir / "simulation_data.hdf5", "r") as f:
            S = f["spikes"]
            n_steps, N = S.shape
            ts, cs = [], []
            for s in range(0, n_steps, CHUNK):
                t, c = np.nonzero(read_window(S, s, min(s + CHUNK, n_steps), N, workers=8))
                ts.append((t + s).astype(np.int32)); cs.append(c.astype(np.int32))
                print(f"spike times {min(s + CHUNK, n_steps)}/{n_steps} ms", flush=True)
            bmtk_ids = f["bmtk_ids"][:]
        t, c = np.concatenate(ts), np.concatenate(cs)
        order = np.lexsort((t, c))
        ptr = np.concatenate([[0], np.cumsum(np.bincount(c, minlength=N))])
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, t=t[order], ptr=ptr, n_steps=n_steps, bmtk_ids=bmtk_ids)
    with np.load(cache) as d:
        return d["t"], d["ptr"], int(d["n_steps"]), d["bmtk_ids"]


# ==========================================
# 2. SUBSAMPLES
# ==========================================
def subsamples(lab, n_spikes, n_sub=N_SUB, n_draws=N_DRAWS, seed=0):
    """[(scheme, group, draw, columns)], columns = None when the group is too small."""
    rng = np.random.default_rng(seed)
    active = lab[n_spikes > 0]
    out = []

    for d in range(n_draws):
        out.append(("random", "all", d, np.sort(rng.choice(active.col.to_numpy(), n_sub, replace=False))))

    # largest-remainder allocation of n_sub over the populations' shares of the recorded core
    share = lab.pop_name.value_counts(normalize=True).sort_index() * n_sub
    alloc = np.floor(share).astype(int)
    alloc.loc[(share - alloc).sort_values(ascending=False).index[:n_sub - alloc.sum()]] += 1
    by_pop = {p: g.col.to_numpy() for p, g in active.groupby("pop_name")}
    for d in range(n_draws):
        cols = [rng.choice(by_pop[p], k, replace=False) for p, k in alloc.items() if k > 0]
        out.append(("proportional", "all", d, np.sort(np.concatenate(cols))))

    for layer in LAYERS:
        pool = active.col[active.layer == layer].to_numpy()
        if len(pool) < n_sub:
            print(f"{layer}: only {len(pool)} active neurons, skipped", flush=True)
            out.append(("layer", layer, 0, None))
            continue
        for d in range(n_draws):
            out.append(("layer", layer, d, np.sort(rng.choice(pool, n_sub, replace=False))))
    return out


# ==========================================
# 3. MEASURES
# ==========================================
def jsd_from_gaussian(centers, pdf):
    """Squared Jensen-Shannon distance (bits) between pdf and N(0, 1)."""
    q = np.exp(-0.5 * centers**2)
    if np.isnan(pdf).any() or pdf.sum() <= 0:
        return np.nan
    return jensenshannon(pdf / pdf.sum(), q / q.sum(), base=2) ** 2


def jsd_modes(centered, vectors, n_modes):
    """JSD to N(0, 1) of the activity projected onto the top n_modes eigenmodes."""
    top = vectors[:, :max(1, min(n_modes, vectors.shape[1]))]
    phi = top @ (top.T @ centered)
    stds = phi.std(axis=1, keepdims=True)
    stds[stds == 0] = 1.0
    centers, pdf = prg.get_one_normalized_distribution(phi / stds, bins=JSD_BINS)
    return jsd_from_gaussian(centers, pdf)


def window_measures(window, dt):
    """z as model_measures.run_prg_pipeline_binary, beta as model_prg_beta.alpha_beta."""
    window = window[window.sum(axis=1) > 0]
    cg_vars = prg.getKstates(window, k=RG_STEPS)[0]
    alpha, _, _ = prg.fit_power_law_with_r2(
        CLUSTER_SIZES, prg.get_meanVariance(cg_vars, k=RG_STEPS), r2_threshold=R2_CUTOFF
    )
    acf = prg.get_autoCorrelation3(cg_vars, sampleSize=SAMPLE_SIZE, k=RG_STEPS)
    _, _, decay_times = prg.get_exponential_fit(acf, binSize=dt, k=RG_STEPS)
    z, _, _ = prg.fit_power_law_with_r2(CLUSTER_SIZES, decay_times, r2_threshold=R2_CUTOFF)
    # Free energy of silence F(K) = -ln P(cluster of K neurons silent in a bin) ~ K^beta
    free_energy = -np.log([np.mean(cg == 0) for cg in cg_vars])
    beta, _, _ = prg.fit_power_law_with_r2(CLUSTER_SIZES, free_energy, r2_threshold=R2_CUTOFF)
    data = window.astype(float)
    centered = data - data.mean(axis=1, keepdims=True)
    _, vectors = prg.descending_eigen(data)
    return {
        "alpha": alpha,
        "z": z,
        "beta": beta,
        "one_minus_beta": 1 - beta,
        "jsd": jsd_modes(centered, vectors, len(window) // 2**(RG_STEPS - 1)),
        "jsd64": jsd_modes(centered, vectors, 64),
        "n_active": len(window),
    }


def windowed(binned, window_bins, dt):
    """Mean and SEM over windows of window_bins bins (NaN when there is no full window)."""
    n_windows = binned.shape[1] // window_bins
    out = {"n_windows": n_windows}
    df = pd.DataFrame([window_measures(binned[:, w * window_bins:(w + 1) * window_bins], dt)
                       for w in range(n_windows)], columns=MEASURE_COLUMNS)
    for col in MEASURE_COLUMNS:
        values = df[col].dropna()
        out[col] = values.mean() if len(values) else np.nan
        out[f"{col}_sem"] = values.std() / np.sqrt(len(values)) if len(values) > 1 else np.nan
    return out


def isi_shuffle(binned):
    """ISI-shuffle surrogate per row (fmri_PRG_utils.surrogateTS)."""
    surrogate = np.zeros_like(binned)
    for k, row in enumerate(binned):
        spikes = np.flatnonzero(row)
        if len(spikes) <= 1:
            surrogate[k] = row
            continue
        isi = np.diff(spikes)
        np.random.shuffle(isi)
        positions = np.concatenate(([spikes[0]], spikes[0] + np.cumsum(isi)))
        surrogate[k, positions[positions < binned.shape[1]]] = 1
    return surrogate


# ==========================================
# 4. ONE SUBSAMPLE
# ==========================================
_T = _PTR = None


def _load(cache):
    global _T, _PTR
    with np.load(cache) as d:
        _T, _PTR = d["t"], d["ptr"]


def compute_subsample(index, scheme, group, draw, cols, n_steps, f, window_bins, bin_ms=None):
    """bin_ms replaces the adaptive bin f <ISI> with a fixed bin."""
    row = {"scheme": scheme, "group": group, "draw": draw}
    if cols is None:
        return {**row, "n_windows": 0}
    trains = [_T[_PTR[c]:_PTR[c + 1]] for c in cols]
    isis = [(tr[-1] - tr[0]) / (len(tr) - 1) for tr in trains if len(tr) >= 2]
    isi = np.mean(isis)
    dt = bin_ms if bin_ms else max(int(round(f * isi)), 1)
    n_bins = n_steps // dt
    binned = np.zeros((len(cols), n_bins), dtype=np.uint8)
    for k, tr in enumerate(trains):
        binned[k, tr[tr < n_bins * dt] // dt] = 1

    np.random.seed(index)
    surrogate = isi_shuffle(binned)

    row.update({
        "n_neurons": len(cols),
        "rate_hz": sum(map(len, trains)) / len(cols) / (n_steps / 1000),
        "mean_isi_ms": isi,
        "bin_ms": dt,
        "n_bins": n_bins,
        "rate_per_bin": binned.mean(),
    })
    with np.errstate(divide="ignore", invalid="ignore"):
        row.update(windowed(binned, window_bins, dt))
        row.update({f"surr_{k}": v for k, v in windowed(surrogate, window_bins, dt).items()})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="PRG/results/<run> (holds simulation_data.hdf5)")
    parser.add_argument("--n-sub", type=int, default=N_SUB, help="neurons per subsample")
    parser.add_argument("--n-draws", type=int, default=N_DRAWS, help="draws per scheme and group")
    parser.add_argument("--f", type=float, default=F, help="bin size as a fraction of the mean ISI")
    parser.add_argument("--bin-ms", type=int, default=None, help="fixed bin (ms) instead of f <ISI>")
    parser.add_argument("--window-bins", type=int, default=WINDOW_BINS, help="bins per window")
    parser.add_argument("--seed", type=int, default=0, help="seed of the subsample draws")
    parser.add_argument("--n-jobs", type=int, default=1, help="parallel worker processes")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing result file")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    binning = f"bin{args.bin_ms}" if args.bin_ms else f"f{args.f:g}"
    out_file = run_dir / "prg" / f"prg_subsamples_n{args.n_sub}_{binning}_wb{args.window_bins}.csv"
    if out_file.exists() and not args.overwrite:
        raise SystemExit(f"{out_file} already exists (use --overwrite to replace it)")

    t, ptr, n_steps, bmtk_ids = spike_times(run_dir)
    lab = labels(bmtk_ids)
    tasks = subsamples(lab, np.diff(ptr), args.n_sub, args.n_draws, args.seed)
    np.savez(out_file.with_name(out_file.stem + "_selection.npz"),
             **{f"{s}_{g}_{d}": c for s, g, d, c in tasks if c is not None})
    del t

    start = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.n_jobs, initializer=_load,
                             initargs=(run_dir / "prg" / "spike_times.npz",)) as pool:
        jobs = [pool.submit(compute_subsample, i, *task, n_steps, args.f, args.window_bins, args.bin_ms)
                for i, task in enumerate(tasks)]
        for done, job in enumerate(as_completed(jobs), start=1):
            rows.append(job.result())
            elapsed = time.time() - start
            print(f"{done}/{len(jobs)} subsamples done, {elapsed / 60:.1f} min elapsed", flush=True)

    df = pd.DataFrame(rows)
    df["scheme"] = pd.Categorical(df.scheme, ["random", "proportional", "layer"], ordered=True)
    df = df.sort_values(["scheme", "group", "draw"]).reset_index(drop=True)
    df.to_csv(out_file, index=False)
    print(f"Saved {len(df)} rows to {out_file}")
    summary = ["bin_ms", "n_windows", "alpha", "z", "one_minus_beta", "jsd64",
               "surr_alpha", "surr_z", "surr_one_minus_beta", "surr_jsd64"]
    print(df.groupby(["scheme", "group"], observed=True, sort=False)
          .agg({c: "mean" for c in summary if c in df}).round(3).to_string())


if __name__ == "__main__":
    main()
