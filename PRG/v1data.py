"""Paths and neuron labels for the V1 GLIF runs on nuredduna."""
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path("/home/kaiofelipe/V1_GLIF_model")
NET = ROOT / "GLIF_network_nll_full" / "network"
LAYERS = ["L1", "L23", "L4", "L5", "L6"]

sys.path.insert(0, str(ROOT / "PRG"))
from loading import read_window  # noqa: E402,F401


def labels(bmtk_ids):
    """One row per recorded column: pop_name, ei (E/I), layer, cls, group.

    pop_name -> node_type_id via network/v1_nodes.h5, -> name via v1_node_types.csv.
    group pools the E cells of a layer and splits inhibitory cells by marker.
    """
    types = pd.read_csv(NET / "v1_node_types.csv", sep=r"\s+")
    pop_of_type = dict(zip(types.node_type_id, types.pop_name))
    with h5py.File(NET / "v1_nodes.h5", "r") as f:
        g = f["nodes/v1"]
        node_id, type_id = g["node_id"][:], g["node_type_id"][:]
    row_of = pd.Series(np.arange(len(node_id)), index=node_id)

    pop = np.array([str(pop_of_type[t]) for t in type_id[row_of.loc[bmtk_ids].to_numpy()]])
    m = [re.match(r"([ei])(\d+)(.*)", p) for p in pop]
    if any(x is None for x in m):
        raise ValueError(f"unexpected pop_names: {sorted(set(pop))}")
    lab = pd.DataFrame({"col": np.arange(len(pop)), "bmtk_id": bmtk_ids, "pop_name": pop,
                        "ei": [x[1].upper() for x in m], "layer": ["L" + x[2] for x in m],
                        "cls": [x[3] for x in m]})
    lab["group"] = np.where(lab.ei == "E", lab.layer + " E", lab.layer + " " + lab.cls)
    return lab
