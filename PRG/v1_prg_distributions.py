"""Momentum-space distributions behind the JSD of v1_prg_subsamples.py (per-layer subsamples, fixed bins).

Recomputes, for every layer draw, the same binned data and ISI-shuffle surrogate (same
draws and seeds as v1_prg_subsamples.py), projects each window onto the top n modes
(n = 64 as jsd64, and N / 32 as jsd), and averages the normalized histograms over windows
and draws. Output: <run>/prg/prg_distributions_n1024_bin<ms>_wb<window_bins>.npz with
centers and pdf_<layer>_<data|surr>_<64|32> (mean over windows, then draws) and the
per-draw pdfs as pdfdraws_<...> [draw, bin].

    python v1_prg_distributions.py results/prg_20261114_004719 --bin-ms 50
"""
import v1_prg_subsamples as v  # noqa: E402  (sets one BLAS thread per process)

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import prg  # noqa: E402


def mode_pdfs(window, modes):
    """Histogram (on v.JSD_BINS) of the window's activity projected onto the top n modes, per n."""
    window = window[window.sum(axis=1) > 0]
    data = window.astype(float)
    centered = data - data.mean(axis=1, keepdims=True)
    _, vectors = prg.descending_eigen(data)
    out = {}
    for name, n in modes.items():
        top = vectors[:, :max(1, min(n, vectors.shape[1]))]
        phi = top @ (top.T @ centered)
        stds = phi.std(axis=1, keepdims=True)
        stds[stds == 0] = 1.0
        out[name] = prg.get_one_normalized_distribution(phi / stds, bins=v.JSD_BINS)[1]
    return out


def layer_draw(index, group, cols, n_steps, bin_ms, window_bins):
    """Mean pdfs over windows of one draw, data and surrogate, binned as compute_subsample."""
    trains = [v._T[v._PTR[c]:v._PTR[c + 1]] for c in cols]
    n_bins = n_steps // bin_ms
    binned = np.zeros((len(cols), n_bins), dtype=np.uint8)
    for k, tr in enumerate(trains):
        binned[k, tr[tr < n_bins * bin_ms] // bin_ms] = 1
    np.random.seed(index)
    surrogate = v.isi_shuffle(binned)
    modes = {"64": 64, "32": len(cols) // 2**(v.RG_STEPS - 1)}
    out = {}
    for kind, x in (("data", binned), ("surr", surrogate)):
        pdfs = [mode_pdfs(x[:, w * window_bins:(w + 1) * window_bins], modes)
                for w in range(n_bins // window_bins)]
        for name in modes:
            out[f"{group}_{kind}_{name}"] = np.mean([p[name] for p in pdfs], axis=0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--bin-ms", type=int, default=50)
    parser.add_argument("--window-bins", type=int, default=v.WINDOW_BINS)
    parser.add_argument("--n-sub", type=int, default=v.N_SUB)
    parser.add_argument("--n-draws", type=int, default=v.N_DRAWS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=16)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    t, ptr, n_steps, bmtk_ids = v.spike_times(run_dir)
    tasks = v.subsamples(v.labels(bmtk_ids), np.diff(ptr), args.n_sub, args.n_draws, args.seed)
    del t
    # index = position in the full task list, the surrogate seed of v1_prg_subsamples.py
    layer_tasks = [(i, g, c) for i, (s, g, _, c) in enumerate(tasks) if s == "layer" and c is not None]
    with np.errstate(divide="ignore", invalid="ignore"), \
            ProcessPoolExecutor(max_workers=args.n_jobs, initializer=v._load,
                                initargs=(run_dir / "prg" / "spike_times.npz",)) as pool:
        results = list(pool.map(layer_draw, *zip(*layer_tasks),
                                *[[x] * len(layer_tasks) for x in (n_steps, args.bin_ms, args.window_bins)]))

    centers = 0.5 * (v.JSD_BINS[:-1] + v.JSD_BINS[1:])
    out = {"centers": centers}
    for key in results[0].keys() | {k for r in results for k in r}:
        draws = np.array([r[key] for r in results if key in r])
        out[f"pdfdraws_{key}"] = draws
        out[f"pdf_{key}"] = draws.mean(axis=0)
    out_file = run_dir / "prg" / f"prg_distributions_n{args.n_sub}_bin{args.bin_ms}_wb{args.window_bins}.npz"
    np.savez(out_file, **out)
    print(f"Saved {out_file}")
    for key in sorted(k for k in out if k.startswith("pdf_") and k.endswith("_64")):
        pdf = out[key]
        print(f"{key}: JSD to N(0,1) of the mean pdf = {v.jsd_from_gaussian(centers, pdf):.4f}")


if __name__ == "__main__":
    main()
