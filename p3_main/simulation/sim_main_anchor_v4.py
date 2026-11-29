"""v4 design variant (00_研究計画/26_ + external review 8): two-phase anchor prediction.
Differences from sim_main_anchor_prediction.py: per task, n_draw anchor sets are drawn from an anchor pool (all 36
directions, or one seeded half A1/A2 of them); all anchors are steered first, so the prediction targets are the
directions NOT in the union of the task's anchors (main test) or the other half (direction-set holdout).
Original docstring follows.

Synthetic power simulation for the P3 main test (plan v2.2 §4.1): anchor prediction on unseen tasks.

Question: how many confirmation tasks (n_conf) and anchors (m) are needed so that, when a shared functional
subspace F exists outside the human coordinates (T2-truth), the test "F predicts the measured steering effects of
unseen directions better than the human candidate H" succeeds with power >= 0.8, while it wrongly favours F at most
5% of the time when H is the true subspace (T1-truth)?

Model (all in the coordinates of the affective span A, dim a; no real data):
  * true gradient of task t: g_t = sqrt(rho) * F c_t + sqrt(1 - rho) * s_t  (unit parts; s_t task-specific, _|_ F)
  * discovery gradients carry estimation noise with variance ratio sigma (as in sim_kill_gate_task_count.py);
    F_hat = top-k of the discovery gradients. H = a k-dim subspace at principal angle theta to F (T2) or H = F (T1).
  * steering direction i (unit, in A) on task t has the measured effect y_ti = d_i . g_t + noise, with noise sd
    = tau x sd_i(d_i . g_t) (tau: measurement noise of a real steering run relative to the spread of true effects).
  * per task: m anchor directions (shared by all candidates; drawn until cond(D_a^T U) <= kappa for every candidate)
    are steered; c_U = argmin |y_a - D_a^T U c|; the remaining directions are predicted by d_i^T U c_U;
    rho_t(U) = corr(prediction, measured effect). Averaged over n_draw anchor draws per task.
  * test: mean over tasks of z(rho_t(F_hat)) - z(rho_t(H)) > 0, one-sided bootstrap over tasks (B = 2000), alpha .05.
Outputs: sim_main_anchor_prediction_results.json (power under T2, false-positive rate under T1, per grid cell).
Usage: python sim_main_anchor_prediction.py [--reps 200] [--dirs real_A_coords.npy]
  --dirs: optional (a x n_dir) array of the real affective directions in A coordinates (whitened or Euclidean), to
  replace the synthetic random directions.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

K = 2
N_DISC = 16
N_DRAW = 5
B = 2000
MAX_TRIES = 200


def orth(m: np.ndarray) -> np.ndarray:
    return np.linalg.qr(m)[0]


def top_k(g: np.ndarray, k: int = K) -> np.ndarray:
    return np.linalg.svd(g, full_matrices=False)[0][:, :k]


def at_angle(f: np.ndarray, theta, rng) -> np.ndarray:
    """theta: one angle for every principal direction, or K angles (one per direction)."""
    a = f.shape[0]
    q = orth(np.concatenate([f, rng.standard_normal((a, K))], axis=1))
    th = np.broadcast_to(np.asarray(theta, float), (K,))
    return orth(np.cos(th) * f + np.sin(th) * q[:, K:2 * K])


def tasks(n: int, f: np.ndarray, rho: float, rng) -> np.ndarray:
    a = f.shape[0]
    sh = f @ rng.standard_normal((K, n))
    sp = rng.standard_normal((a, n))
    sp -= f @ (f.T @ sp)
    return np.sqrt(rho) * sh / np.linalg.norm(sh, axis=0) + np.sqrt(1 - rho) * sp / np.linalg.norm(sp, axis=0)


def noisy(g: np.ndarray, sigma: float, rng) -> np.ndarray:
    e = rng.standard_normal(g.shape)
    return g + np.sqrt(sigma) * e / np.linalg.norm(e, axis=0)


def anchor_draw(D: np.ndarray, m: int, cands: list[np.ndarray], kappa: float, rng, pool=None):
    pool = np.arange(D.shape[1]) if pool is None else pool
    for _ in range(MAX_TRIES):
        idx = rng.choice(pool, m, replace=False)
        if all(np.linalg.cond(D[:, idx].T @ U) <= kappa for U in cands):
            return idx
    return None


def pred_corr(D: np.ndarray, y: np.ndarray, idx: np.ndarray, U: np.ndarray, rest: np.ndarray) -> float:
    c = np.linalg.lstsq(D[:, idx].T @ U, y[idx], rcond=None)[0]
    p = D[:, rest].T @ U @ c
    r = np.corrcoef(p, y[rest])[0, 1]
    return float(np.clip(r, -0.999, 0.999))


def one_rep(D, n_conf, m, tau, rho, sigma, theta, kappa, truth, rng, holdout=False) -> tuple[bool, float, bool]:
    a, n = D.shape
    f = orth(rng.standard_normal((a, K)))
    h = at_angle(f, theta, rng) if truth == "T2" else f
    disc = noisy(tasks(N_DISC, f, rho, rng), sigma, rng)
    half = rng.permutation(n)
    halves = (half[: n // 2], half[n // 2:])
    if holdout:     # F re-estimated inside the span of the anchor half only
        F_half = [top_k(orth(D[:, hh]) @ (orth(D[:, hh]).T @ disc)) for hh in halves]
    f_hat = top_k(disc)
    G = tasks(n_conf, f, rho, rng)
    dz, ok = [], True
    for t in range(n_conf):
        y0 = D.T @ G[:, t]
        y = y0 + tau * np.std(y0) * rng.standard_normal(len(y0))
        s = t % 2
        pool = halves[s] if holdout else None
        U = F_half[s] if holdout else f_hat
        sets = []
        for _ in range(N_DRAW):
            idx = anchor_draw(D, m, [U, h], kappa, rng, pool)
            if idx is None:
                ok = False
                continue
            sets.append(idx)
        if not sets:
            continue
        union = np.unique(np.concatenate(sets))
        rest = halves[1 - s] if holdout else np.setdiff1d(np.arange(n), union)
        zs = [np.arctanh(pred_corr(D, y, idx, U, rest)) - np.arctanh(pred_corr(D, y, idx, h, rest)) for idx in sets]
        dz.append(np.mean(zs))
    if len(dz) < 2:
        return False, float("nan"), False
    dz = np.asarray(dz)
    boot = dz[rng.integers(0, len(dz), (B, len(dz)))].mean(1)
    p = float(np.mean(boot <= 0))
    return bool(p < 0.05), float(dz.mean()), ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--dirs", default=None)
    ap.add_argument("--a_dim", type=int, default=36, help="affective span dim (v3.1 directions: 36 affect dirs)")
    ap.add_argument("--out", default=str(Path(__file__).with_name("sim_main_anchor_prediction_results.json")))
    ap.add_argument("--n_draw", type=int, default=3)
    ap.add_argument("--holdout", action="store_true", help="direction-set holdout (anchors from one half)")
    ap.add_argument("--v33", action="store_true",
                    help="grid at the v3.3 kill-experiment estimates (rho ~ .7, sigma ~ .005, observed principal angles)")
    a = ap.parse_args()
    global N_DRAW
    N_DRAW = a.n_draw
    rng = np.random.default_rng(20261128)
    if a.dirs:
        D = np.load(a.dirs)
    else:
        D = rng.standard_normal((a.a_dim, a.a_dim))
    D = D / np.linalg.norm(D, axis=0)
    if a.v33:
        # principal angles F^A_2 vs the closest human candidates (p3k_v33_theta_exploratory.json, Euclidean):
        # H_VA_ext_nrc (41, 73) deg, H_VA_sun (56, 83) deg; sigma .25 kept as a conservative check
        grid = itertools.product([10, 15, 20, 30], [4], [0.25, 1.0, 2.0], [0.7], [0.25],
                                 [np.deg2rad((41, 73)), np.deg2rad((56, 83))], [10.0])
    else:
        grid = itertools.product([6, 10, 15, 20, 30],       # confirmation tasks
                             [2, 3, 4, 6],              # anchors per task
                             [0.25, 0.5, 1.0],          # steering measurement noise tau
                             [0.5, 0.7],                # shared fraction rho (replace by the kill-experiment estimate)
                             [0.25, 0.5],               # estimation noise sigma (idem)
                             [np.deg2rad(45), np.deg2rad(60)],  # angle H <-> F under T2
                             [10.0])                    # condition-number threshold kappa
    rows = []
    for n_conf, m, tau, rho, sigma, theta, kappa in grid:
        row = {"n_conf": n_conf, "m": m, "tau": tau, "rho": rho, "sigma": sigma,
               "theta_deg": np.round(np.rad2deg(theta)).astype(int).tolist(), "kappa": kappa}
        for truth in ("T2", "T1"):
            r = [one_rep(D, n_conf, m, tau, rho, sigma, theta, kappa, truth, rng, a.holdout) for _ in range(a.reps)]
            row[f"{truth}_pass_rate"] = float(np.mean([x[0] for x in r]))
            row[f"{truth}_mean_dz"] = float(np.nanmean([x[1] for x in r]))
            row[f"{truth}_anchor_ok"] = float(np.mean([x[2] for x in r]))
        rows.append(row)
        print(json.dumps(row), flush=True)
    Path(a.out).write_text(json.dumps({"K": K, "n_disc": N_DISC, "n_draw": N_DRAW, "reps": a.reps,
                                       "a_dim": int(D.shape[0]), "n_dir": int(D.shape[1]),
                                       "dirs": a.dirs, "holdout": a.holdout, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
