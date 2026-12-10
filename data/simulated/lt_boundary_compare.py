"""Score linear triangulation with two boundary methods:
marching squares (ClonArch) vs marching triangles (Pipeline 2).
Each method is compared with the ground truth drawn by the SAME method."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import metrics

BASE_DIR = Path(__file__).resolve().parent
d = np.load(BASE_DIR / "maps" / "results_lt_0.5.npz")
T = float(d["threshold"])
N = d["mask"].shape[0]

# marching triangles on the zero-margined grid (same frame as marching squares)
rows, cols = np.mgrid[0:N + 2, 0:N + 2]
Tri = mtri.Triangulation(cols.ravel(), rows.ravel())

def marching_triangles(field):
    padded = np.pad(field, 1)
    if padded.max() < T:
        return []
    fig, ax = plt.subplots()
    cs = ax.tricontour(Tri, padded.ravel(), levels=[T])
    plt.close(fig)
    return [seg.tolist() for seg in cs.allsegs[0]]

results = []
for k in range(1, int(d["n_clones"]) + 1):
    gt, lt = d[f"gt_{k}"], d[f"lt_{k}"]
    saved = json.loads(str(d[f"contours_{k}"]))   # marching-squares contours from lt_interpolate.py

    ms = metrics.evaluate_clone(gt, lt, T, T, saved["gt"], saved["lt"])
    mt = metrics.evaluate_clone(gt, lt, T, T, marching_triangles(gt), marching_triangles(lt))

    results.append({"clone": k, "method": "LT + marching squares", **ms})
    results.append({"clone": k, "method": "LT + marching triangles", **mt})

df = pd.DataFrame(results)
print("\nPer clone:")
print(df.pivot(index="clone", columns="method", values=["iou", "bde", "hausdorff"]).round(3))
print("\nMean over clones (BDE/Hausdorff skip clones with no boundary):")
print(df.groupby("method")[["iou", "bde", "hausdorff"]].mean().round(4))
df.to_csv(BASE_DIR / "maps" / "metrics_lt_boundaries_0.5.csv", index=False)