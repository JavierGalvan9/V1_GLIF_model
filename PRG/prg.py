"""Phenomenological renormalization group (PRG) on voxel time series.

Minimal copy of the functions from fmri_PRG_utils.py used for the paper
figures (logic unchanged).
"""
import numpy as np
from scipy.optimize import curve_fit


# ==========================================
# 1. REAL-SPACE COARSE-GRAINING
# ==========================================
def coarseGrain(x, oldclu_idx):
    corrMatrix = np.corrcoef(x)
    N = len(corrMatrix[0])
    t = len(x[0])
    halfN = int(N / 2)
    z = np.zeros((halfN, t), dtype=np.float64)
    newclu_idx = [[] for _ in range(halfN)]

    for i in range(N):
        corrMatrix[i, i] = -np.inf

    corrMatrix_copy = corrMatrix.copy()
    for i in range(halfN):
        idx = np.unravel_index(np.argmax(corrMatrix_copy), corrMatrix_copy.shape)
        z[i, :] = x[idx[0]] + x[idx[1]]
        newclu_idx[i] = np.hstack((oldclu_idx[idx[0]], oldclu_idx[idx[1]]))
        corrMatrix_copy[idx[0]] = -np.inf
        corrMatrix_copy[idx[1]] = -np.inf
        corrMatrix_copy[:, idx[0]] = -np.inf
        corrMatrix_copy[:, idx[1]] = -np.inf

    return z, corrMatrix_copy, newclu_idx


def getKstates(binary_array, k=6):
    cGrainedVar = [[] for _ in range(k)]
    corrMatrix = [[] for _ in range(k)]
    clu_idx = [[] for _ in range(k)]

    cGrainedVar[0] = binary_array.astype(np.float64)
    clu_idx[0] = np.arange(len(binary_array[:, 0]))

    for i in range(1, k):
        cGrainedVar[i], corrMatrix[i], clu_idx[i] = coarseGrain(cGrainedVar[i - 1], clu_idx[i - 1])

    return cGrainedVar, corrMatrix, clu_idx


def get_meanVariance(cGrainedVar, k):
    meanVar = np.zeros((k))
    for i in range(k):
        for j in range(len(cGrainedVar[i])):
            meanVar[i] += np.var(cGrainedVar[i][j])
        meanVar[i] = meanVar[i] / len(cGrainedVar[i])
    return meanVar


def get_autoCorrelation3(cGrainedVar, sampleSize, k):
    mean_autoCorr = []
    for i in range(k):
        nVariables = len(cGrainedVar[i])
        cluster_acfs = []
        for j in range(nVariables):
            x = cGrainedVar[i][j]
            nSamples = len(x) // sampleSize
            sample_acfs = []
            for l in range(nSamples):
                start = l * sampleSize
                stop = (l + 1) * sampleSize
                data = x[start:stop]
                dx = data - np.mean(data)

                ac = np.correlate(dx, dx, mode="full")
                lags = np.arange(-(sampleSize - 1), sampleSize)
                ac = ac / (sampleSize - np.abs(lags))

                zero_lag = sampleSize - 1
                if ac[zero_lag] > 0:
                    ac = ac / ac[zero_lag]
                    sample_acfs.append(ac)
            if sample_acfs:
                cluster_acfs.append(np.mean(sample_acfs, axis=0))
        mean_autoCorr.append(np.mean(cluster_acfs, axis=0))
    return mean_autoCorr


# ==========================================
# 2. FITS
# ==========================================
def exponential_function(x, a, b, c):
    return a * np.exp(-x / b) + c


def get_exponential_fit(y, binSize, k):
    firstPoint = int((len(y[0]) - 1) / 2)
    fitParams = [np.zeros(3) for _ in range(k)]
    fitCov = [np.zeros((3, 3)) for _ in range(k)]
    decayTime = np.zeros(k)

    for i in range(k):
        x = (np.arange(len(y[i])) - (len(y[i]) - 1) / 2) * binSize
        firstDecay = firstPoint + np.argmin(abs(y[i][firstPoint:(firstPoint + 11)] - 1 / np.e))

        if abs(y[i][firstDecay] - 1 / np.e) < abs(y[i][firstDecay] - 0.1):
            tau0 = x[firstDecay]
        else:
            tau0 = binSize - binSize / (0.9 * np.e)

        try:
            fitParams[i], fitCov[i] = curve_fit(
                exponential_function,
                x[firstPoint:(firstPoint + 11)],
                y[i][firstPoint:(firstPoint + 11)],
                p0=[1, tau0, 0],
                maxfev=2000,
            )
            decayTime[i] = fitParams[i][1]
        except Exception:
            decayTime[i] = np.nan

    return fitParams, fitCov, decayTime


def fit_power_law_with_r2(x, y, r2_threshold=0.80):
    """
    Fits y = a * x^b in log-log space and returns (slope, r2, status_flag).
    Status flags: 'ok', 'low_r2', 'insufficient_data'
    """
    valid = (x > 0) & (y > 0) & (~np.isnan(x)) & (~np.isnan(y)) & (~np.isinf(y))
    if np.sum(valid) < 3:
        return np.nan, np.nan, 'insufficient_data'

    log_x = np.log(x[valid])
    log_y = np.log(y[valid])

    slope, intercept = np.polyfit(log_x, log_y, 1)

    y_pred = intercept + slope * log_x
    ss_res = np.sum((log_y - y_pred) ** 2)
    ss_tot = np.sum((log_y - np.mean(log_y)) ** 2)

    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    if r2 < r2_threshold:
        return np.nan, r2, 'low_r2'

    return slope, r2, 'ok'


# ==========================================
# 3. MOMENTUM-SPACE COARSE-GRAINING
# ==========================================
def descending_eigen(timeseries):
    """Calculates covariance eigenvalues and eigenvectors sorted in descending order."""
    cov = np.cov(timeseries)
    eigenValues, eigenVectors = np.linalg.eigh(cov)

    idx = eigenValues.argsort()[::-1]
    return eigenValues[idx], eigenVectors[:, idx]


def one_momentum_transform(timeseries, k, N):
    """Performs momentum space projection onto top N/(2^k) eigenmodes and standardizes mode activity."""
    Kcutoff = int(N / (2**k))
    if Kcutoff < 1:
        Kcutoff = 1

    demeaned_ts = timeseries - np.mean(timeseries, axis=1, keepdims=True)
    _, eigenVectors = descending_eigen(timeseries)

    # Projector matrix P = V_k @ V_k^T (N x N)
    V_k = eigenVectors[:, :Kcutoff]
    projector = V_k @ V_k.T

    # Matrix projection: Phi_k = P @ X
    phi_k = projector @ demeaned_ts

    # Standardize variance per mode/node
    stds = np.std(phi_k, axis=1, keepdims=True)
    stds[stds == 0] = 1.0
    phi_k /= stds

    return phi_k


def get_one_normalized_distribution(cGrainedVar, bins=None):
    """Calculates the normalized probability density distribution across all nodes/variables."""
    if bins is None:
        bins = np.linspace(-10, 10, 200)

    pdf, bin_edges = np.histogram(cGrainedVar.ravel(), bins=bins, density=True)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    return bin_centers, pdf


# ==========================================
# 4. PIPELINE
# ==========================================
def run_prg_pipeline_fmri(
    roi_timeseries,
    rg_steps=6,
    sample_size=100,
    tr_sec=0.8,
    z_threshold=1.0,
    r2_threshold=0.80,
    num_bins=200,
    bin_range=(-10, 10),
):
    """Binarizes a (voxels x time) series and returns alpha, z and momentum-space distributions."""
    N_rois, T_time = roi_timeseries.shape
    cluster_sizes = np.array([2**i for i in range(rg_steps)])

    # 1. Z-score and binarize
    ts_mean = np.mean(roi_timeseries, axis=1, keepdims=True)
    ts_std = np.std(roi_timeseries, axis=1, keepdims=True)
    ts_std[ts_std == 0] = 1.0
    zscored = (roi_timeseries - ts_mean) / ts_std
    bin_data = (zscored > z_threshold).astype(int)

    # 2. Real-space coarse-graining
    cg_vars = getKstates(bin_data, k=rg_steps)[0]

    # 3. Alpha: variance scaling
    mean_var = get_meanVariance(cg_vars, k=rg_steps)
    alpha_val, _, alpha_status = fit_power_law_with_r2(
        cluster_sizes, mean_var, r2_threshold=r2_threshold
    )

    # 4. z: autocorrelation decay-time scaling
    mean_acf = get_autoCorrelation3(cg_vars, sampleSize=sample_size, k=rg_steps)
    _, _, decay_times = get_exponential_fit(mean_acf, binSize=tr_sec, k=rg_steps)
    z_val, _, z_status = fit_power_law_with_r2(
        cluster_sizes, decay_times, r2_threshold=r2_threshold
    )

    # 5. Momentum-space distributions at each step
    bins = np.linspace(bin_range[0], bin_range[1], num_bins)
    pdfs_by_step = []
    for k in range(rg_steps):
        phi_k = one_momentum_transform(bin_data, k=k, N=N_rois)
        bin_centers, pdf_k = get_one_normalized_distribution(phi_k, bins=bins)
        pdfs_by_step.append(pdf_k)

    return {
        "alpha": alpha_val,
        "alpha_status": alpha_status,
        "z": z_val,
        "z_status": z_status,
        "momentum_dists": (bin_centers, pdfs_by_step),
    }
