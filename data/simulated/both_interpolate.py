import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from simulate_dataset import run_simulation
from scipy.spatial import cKDTree
import json
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_JS_FILE = BASE_DIR / "../../dist/marchingsquares-isolines.js"
DEFAULT_JS_SCRIPT = BASE_DIR / "get_contours.js"
OUT_DIR = BASE_DIR / "maps"   # = data/simulated/maps when this file lives in data/simulated

"""Compare original ClonArch interpolation with weighted KNN on simulated data."""






def random_cell_mask(n_rows, n_cols, sample_fraction=0.25, seed=43):
    rng = np.random.default_rng(seed)
    total = n_rows * n_cols
    k = int(round(total * sample_fraction))
    flat = np.zeros(total, dtype=bool)
    if k > 0:
        flat[rng.choice(total, size=k, replace=False)] = True
    return flat.reshape((n_rows, n_cols))


def get_clone_field(matrix_u, N, clone_idx=0, order="F"):
    # matrix_u has shape (N*N, num_clones); f_row = r + N * c 
    arr = np.asarray(matrix_u[:, clone_idx], dtype=float)
    return arr.reshape((N, N), order=order).T


def mean_square_err(N,ground_truth,new,mask):
    # Mean square error of non-masked values

    invert = ~mask

    mean = (ground_truth[invert]-new[invert])**2

    mse = mean.sum()/len(ground_truth[invert])
    print(mse)
    return mse

def marching_squares(
    mutant_matrix: np.ndarray,
    threshold: float = 0.01,
    js_file: str | Path = DEFAULT_JS_FILE,
    js_script: str | Path = DEFAULT_JS_SCRIPT,
    options: dict | None = None,
) -> list:
    arr = np.asarray(mutant_matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D mutant matrix, got shape {arr.shape}.")

    payload = {
        "matrix": arr.tolist(),
        "threshold": float(threshold),
        "options": options or {},
        "js_path": str(Path(js_file).resolve()),
    }

    result = subprocess.run(
        ["node", str(Path(js_script).resolve())],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(result.stdout)

def is_outer_frame(path, rows, cols, tol=1e-6):
    pts = np.asarray(path, dtype=float)
    if pts.ndim != 2 or len(pts) < 4:
        return False
    xs, ys = pts[:, 0], pts[:, 1]
    spans_x = (xs.min() <= tol) and (xs.max() >= (cols - 1) - tol)
    spans_y = (ys.min() <= tol) and (ys.max() >= (rows - 1) - tol)
    all_on_border = np.all(
        (np.abs(xs) <= tol)
        | (np.abs(xs - (cols - 1)) <= tol)
        | (np.abs(ys) <= tol)
        | (np.abs(ys - (rows - 1)) <= tol)
    )
    return spans_x and spans_y and all_on_border

def plot_contours(contours, matrix, name, id, prop, title=None, label="Mutant proportion", out_dir=OUT_DIR):
    rows, cols = np.asarray(matrix).shape
    fig, ax = plt.subplots(figsize=(6, 6))

    im = ax.imshow(matrix, origin="upper", vmin=0,vmax=1)
    fig.colorbar(im, ax=ax,label=label)

    for path in contours:
        if is_outer_frame(path, rows, cols):
            continue
        pts = np.asarray(path, dtype=float)
        if pts.ndim == 2 and pts.shape[0] >= 2:
            ax.plot(pts[:, 0], pts[:, 1], color="red", linewidth=1.8)

    plt.tight_layout()
    if title is None:
        title = f"Simulated Dataset:\n Mutant {id+1} Linear Interpolation, {int(prop*100)}% known"
    plt.title(title)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / f"{id+1}_{prop}_{name}.png")
    plt.close()


def margins(one,N):

    one = np.insert(one, 0, values=np.zeros(N), axis=0)
    one = np.insert(one, len(one), values = np.zeros(N), axis=0)
    one = np.insert(one, 0, values = np.zeros(N+2), axis=1)
    one = np.insert(one, len(one[0]), values = np.zeros(N+2), axis=1)

    return one

def bilin_interp(gt,mask):
    # Perform bilinear interpolation on a clone layer.

    ONE = pd.DataFrame(gt) # convert to dataframe

    ONE[~mask] = np.nan
    
    row = ONE.interpolate(method='linear', limit_direction='both', axis=1)
    col = ONE.interpolate(method='linear', limit_direction='both', axis=0)

    avg = (row + col) / 2
    
    interpolated = np.array(avg)

    return interpolated





def weighted_knn_interpolation(gt, mask, k=16, p=2):
    """Predict unobserved cells using inverse-distance weighted neighbors."""
    gt = np.asarray(gt, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if gt.ndim != 2 or mask.shape != gt.shape:
        raise ValueError("gt and mask must have matching 2D shapes")
    if not mask.any() or k < 1 or p < 0:
        raise ValueError("Need observed cells, k >= 1 and p >= 0")
    points = np.argwhere(mask)
    values = gt[mask]
    result = gt.copy()
    query = np.argwhere(~mask)
    if not len(query):
        return result
    k = min(k, len(points))
    distances, indices = cKDTree(points).query(query, k=k)
    if k == 1:
        distances, indices = distances[:, None], indices[:, None]
    weights = distances ** (-float(p))
    result[~mask] = (weights * values[indices]).sum(axis=1) / weights.sum(axis=1)
    return result


def plot_comparison(panels, mask, path, suptitle=""):
    """
    panels: list of dicts {title, field (margined), contours: {color: [paths]}, label}
    mask  : (N, N) bool of observed cells (drawn as white dots)
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.6))
    axes = np.atleast_1d(axes)
    obs_r, obs_c = np.where(mask)
    for ax, p in zip(axes, panels):
        field = np.asarray(p["field"])
        rows, cols = field.shape
        im = ax.imshow(field, origin="upper", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046, label=p.get("label", ""))
        ax.scatter(obs_c + 1, obs_r + 1, s=4, c="white", alpha=0.7)   # +1: margin
        for color, paths in p["contours"].items():
            for pts in paths:
                if is_outer_frame(pts, rows, cols):
                    continue
                pts = np.asarray(pts, dtype=float)
                if pts.ndim == 2 and pts.shape[0] >= 2:
                    ax.plot(pts[:, 0], pts[:, 1], color=color, linewidth=1.6)
        ax.set_title(p["title"], fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(suptitle)
    plt.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=130)
    plt.close()


def save_results(path, arrays, contours_by_clone, mask, threshold, levels, prop):
    """Write fields + contours so metrics.py can score them without re-running anything."""
    payload = dict(arrays)
    for k, c in contours_by_clone.items():
        payload[f"contours_{k}"] = np.array(json.dumps(c))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path, mask=np.asarray(mask), threshold=threshold, levels=np.array(levels, dtype=float),
        prop=prop, n_clones=len(contours_by_clone), **payload,
    )
    print(f"Saved {path}")


def main():

    # Number of rows/cols
    N = 20
    NORMAL_PURITY_THRESHOLD = 0.20

    # Phylogeny Tree (contains 5 clone species, including 1)
    phylogeny = {   
        "1": [2, 3],
        "2": [],
        "3": [4, 5],
        "4": [],
        "5": []
    }

    # Proportion of biopsies to include during interpolation
    prop = 0.5



    # First, we run the simulation to get our ground truth dataset.
    # This shows proportion of each biopsy that is each clone species.
    _,matrix_u,_,_ = run_simulation(N,NORMAL_PURITY_THRESHOLD,phylogeny,seed=43,show_plot=False)
    matrix_u = np.array(matrix_u)

    # Second, we randomly select which biopsies we interpolate from. This mask is conserved across all interpolations in the dataset.
    mask = random_cell_mask(N,N,prop)

    T = 0.1
    K, P = 16, 2
    saved_arrays, saved_contours = {}, {}
    out_dir = OUT_DIR
    
    for id in range(len(phylogeny)):
        gt = get_clone_field(matrix_u, N, id)
        bilinear = bilin_interp(gt.copy(), mask)
        knn = weighted_knn_interpolation(gt, mask, k=K, p=P)
        gt_m, bilinear_m, knn_m = [margins(a, N) for a in (gt, bilinear, knn)]
        ms_opts = dict(js_file=DEFAULT_JS_FILE, options={"requireLineFrame": False})
        contours_gt = marching_squares(gt_m, threshold=T, **ms_opts)
        contours_bilinear = marching_squares(bilinear_m, threshold=T, **ms_opts)
        contours_knn = marching_squares(knn_m, threshold=T, **ms_opts)
        plot_comparison([
            {"title": "Ground truth", "field": gt_m, "label": "U", "contours": {"red": contours_gt}},
            {"title": "Original linear interpolation + MS", "field": bilinear_m, "label": "U", "contours": {"red": contours_bilinear}},
            {"title": f"Weighted KNN (k={K}, p={P}) + MS", "field": knn_m, "label": "U", "contours": {"red": contours_knn}},
        ], mask, out_dir / f"{id+1}_{prop}_comparison.png",
            suptitle=f"Mutant {id+1}, {int(prop*100)}% observed")
        j = id + 1
        saved_arrays.update({f"gt_{j}": gt, f"bilinear_{j}": bilinear, f"knn_{j}": knn})
        saved_contours[j] = {"gt": contours_gt, "bilinear": contours_bilinear, "knn": contours_knn}
        for name, field in [("bilinear", bilinear), ("knn", knn)]:
            valid = ~mask & np.isfinite(field)
            mse = np.mean((gt[valid] - field[valid])**2) if valid.any() else np.nan
            print(f"Clone {j}, {name}: held-out MSE={mse:.6f}, coverage={valid.sum() / max(1, (~mask).sum()):.1%}")
    saved_arrays.update(knn_k=np.array(K), knn_p=np.array(P))
    save_results(out_dir / f"results_{prop}.npz", saved_arrays, saved_contours, mask, T, (), prop)


if __name__ == "__main__":
    main()
