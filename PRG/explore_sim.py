import os
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from v1data import LAYERS, ROOT, labels, read_window

RUN = f"{ROOT}/PRG/results/prg_20261113_151317"
SIM = f"{RUN}/simulation_data.hdf5"
OUT = f"{RUN}/explore"
os.makedirs(OUT, exist_ok=True)
CHUNK = 2000  # ms per read (~130 MB of spikes)

# ---- labels: E cells pooled per layer, inhibitory split by marker (Pvalb/Sst/Vip; L1 is Htr3a only)
with h5py.File(SIM, "r") as f:
    bmtk = f["bmtk_ids"][:]
    T, N = f["spikes"].shape
lab = labels(bmtk)
pop = lab.pop_name.to_numpy()
order =sorted(lab.group.unique(), key=lambda s: (LAYERS.index(s.split()[0]), s.split()[1] != "E", s))
gidx = {g: np.flatnonzero(lab.group.to_numpy() == g) for g in order}
print(f"{N} recorded neurons, {T} ms; pop_names: {sorted(set(pop))}")

# ---- one pass over spikes: per-neuron counts + per-group population activity (1 ms bins)
counts = np.zeros(N, np.int64)
pop_act = np.zeros((T, len(order)), np.int32)
with h5py.File(SIM, "r") as f:
    S = f["spikes"]
    for s in range(0, T, CHUNK):
        x = read_window(S, s, min(s + CHUNK, T), N, workers=8)
        counts += x.sum(0, dtype=np.int64)
        for k, g in enumerate(order):
            pop_act[s:s + len(x), k] = x[:, gidx[g]].sum(1)
        if s == 0:
            raster = x[:1000]
        print(f"spikes {s + len(x)}/{T} ms", flush=True)

lab["rate_hz"] = counts / (T / 1000)
lab.to_csv(f"{OUT}/neuron_labels_rates.csv", index=False)
np.savez_compressed(f"{OUT}/pop_activity_1ms.npz", pop_act=pop_act, groups=np.array(order))

summ = (lab.groupby("group").rate_hz
        .agg(n="size", mean="mean", median="median", silent=lambda r: (r == 0).mean())
        .loc[order])
print("\nfiring rates (Hz) per group\n", summ.round(3).to_string())
summ.to_csv(f"{OUT}/rates_by_group.csv")

# ---- raster: first 1 s, all neurons sorted by group
rank = np.empty(N, int)
rank[np.concatenate([gidx[g] for g in order])] = np.arange(N)
t, c = np.nonzero(raster)
fig, ax = plt.subplots(figsize=(10, 8))
ax.scatter(t, rank[c], s=0.3, c=np.where(lab.ei.to_numpy()[c] == "E", "tab:red", "tab:blue"), lw=0)
y = 0
for g in order:
    ax.axhline(y, color="0.8", lw=0.5); ax.text(1005, y + len(gidx[g]) / 2, g, fontsize=6, va="center")
    y += len(gidx[g])
ax.set(xlim=(0, 1000), ylim=(N, 0), xlabel="time (ms)", ylabel="neuron (sorted by group)",
       title="Gray screen, first 1 s (red E, blue I)")
fig.savefig(f"{OUT}/raster_1s.png", dpi=200, bbox_inches="tight")

# ---- population rate per group, first 5 s, 10 ms bins
fig, axes = plt.subplots(len(LAYERS), 1, figsize=(10, 9), sharex=True)
for ax, L in zip(axes, LAYERS):
    for k, g in enumerate(order):
        if g.startswith(L + " "):
            r = pop_act[:5000, k].reshape(-1, 10).sum(1) / len(gidx[g]) / 0.01
            ax.plot(np.arange(500) * 10, r, lw=0.8, label=g.split()[1])
    ax.set_ylabel(f"{L}\nHz"); ax.legend(fontsize=6, loc="upper right", ncol=4)
axes[-1].set_xlabel("time (ms)")
fig.savefig(f"{OUT}/pop_rates_5s.png", dpi=150, bbox_inches="tight")

# ---- voltage traces: a few typical neurons (rate near group median), first 2 s
with h5py.File(SIM, "r") as f:
    V = read_window(f["voltages"], 0, 2000, N, workers=8)
pick = [g for g in ["L23 E", "L23 Pvalb", "L4 E", "L4 Sst", "L5 E", "L6 E"] if g in gidx]
fig, axes = plt.subplots(len(pick), 1, figsize=(10, 1.6 * len(pick)), sharex=True)
for ax, g in zip(np.atleast_1d(axes), pick):
    ids = gidx[g]; r = lab.rate_hz.to_numpy()[ids]
    i = ids[np.argmin(np.abs(r - np.median(r[r > 0]))) if (r > 0).any() else 0]
    ax.plot(V[:, i].astype(np.float32), lw=0.6)
    ax.axhline(1, color="r", ls=":", lw=0.6)
    ax.set_ylabel(g, fontsize=8); ax.set_title(f"col {i}, {lab.rate_hz[i]:.2f} Hz", fontsize=7, loc="right")
np.atleast_1d(axes)[-1].set_xlabel("time (ms)")
fig.savefig(f"{OUT}/voltages_2s.png", dpi=150, bbox_inches="tight")
print("done ->", OUT)
