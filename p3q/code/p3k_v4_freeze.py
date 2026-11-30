"""P3 main experiment v4.1 (design 00_研究計画/29_本実験設計_錨予測_v4.1_20261130.md §2): freeze everything the
anchor prediction needs BEFORE any steering of the new tasks. CPU only; inputs are the v3.3 gradients.

Frozen (all in the coordinates of the affective span A, Euclidean metric = the v3.3 primary metric):
  D_A        36 x 36   A-coordinates of the 36 unit affect directions (columns), with names / groups
  F          36 x 2    top-2 of the 37 valid v3.3 tasks (shared gradient, mean of maps 1 and 2)
  F1         36 x 1    first column of F (nested comparison)
  F_disc     36 x 2    top-2 of the 16 v3.3 discovery tasks (secondary)
  F_Vtrain, F_Ntrain   top-2 of the V-only (23) / N-only (14) training tasks (H-core, secondary)
  F_A1, F_A2 36 x 2    top-2 of the 37 tasks inside span(D_A[:, A1]) / span(D_A[:, A2]) (direction-set holdout)
  H_*        36 x k    human candidates and H_mag / H_ctrl (orthonormalized A-coordinates). For prediction only the
                       span of QA^T H matters (d in A: d^T H = (QA^T d)^T (QA^T H)); the captures here are therefore
                       higher than the unnormalized captures of p3k_kill_tests for bases partly outside A (H_mag)
  A1, A2               family-stratified seeded halves of the 36 directions (18 / 18)
  anchors              per new task: side s_t in {A1, A2} (balanced within V and within N) and 3 sets of 4 anchors
                       from that side with cond(D_a^T U) <= KAPPA for U in {F, H_VA_sun, F_{s_t}}
  rand       1000      random 2-dim subspaces of A accepted only if cond <= KAPPA on every anchor set (same criterion)
  fitm       200       F rotated toward random orthogonal directions so that its capture of the 37 training gradients
                       is drawn uniformly within .05 below that of F (training-fit-matched; secondary)
Usage: python p3k_v4_freeze.py --grad_dir .../Llama-3.1-8B-Instruct_L13 --dirs directions_L13.npz
       --plan3 p3k_v3_task_plan.json --eligible3 p3k_eligibility.json --plan4 p3k_v4_task_plan.json --out frozen_v4
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import p3k_kill_tests as kt
from p3k_common import captured, orth, orth_basis, top_k

SEED = {"split_A": 20261211, "side": 20261212, "anchors": 20261213, "rand": 20261214, "fitm": 20261215}
K, M_ANCH, N_SETS, KAPPA = 2, 4, 3, 10.0
N_RAND, N_FITM, FIT_TOL = 1000, 200, 0.05
FAMILIES = ("cat", "app", "va_ext", "va_sun")


def cond_ok(Da: np.ndarray, U: np.ndarray) -> bool:
    return bool(np.linalg.cond(Da.T @ orth(U)) <= KAPPA)


def split_A(groups: list[str], rng) -> tuple[np.ndarray, np.ndarray]:
    """Family-stratified halves; odd-sized families alternate the extra member between A1 and A2."""
    A1, A2, extra_to_1 = [], [], True
    for fam in FAMILIES:
        idx = rng.permutation([i for i, g in enumerate(groups) if g == fam])
        h = len(idx) // 2
        if len(idx) % 2:
            h += int(extra_to_1)
            extra_to_1 = not extra_to_1
        A1 += list(idx[:h])
        A2 += list(idx[h:])
    return np.sort(A1), np.sort(A2)


def main():
    ap = argparse.ArgumentParser()
    for k in ("grad_dir", "dirs", "plan3", "eligible3", "plan4", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- the v3.3 tasks and split, exactly as in the verdict
    plan3 = json.load(open(a.plan3))
    el = set(json.load(open(a.eligible3))["eligible"])
    kt.TASKS = tuple(t for t in sorted(plan3, key=lambda t: (t[0] != "V", int(t[1:]))) if t in el)
    kt.ALL_MAPS = ("1", "2")
    data = kt.load_grad_dir(Path(a.grad_dir), ["1", "2"])
    T = data["tasks"]
    valid = [t for t in kt.TASKS if t in T and all(T[t]["enter"][m] for m in ("1", "2"))]
    sp = kt.split_tasks(valid, kt.SEED["task_split"], "confirmation")
    g = lambda t: np.mean([T[t]["g"][m] for m in ("1", "2")], 0)
    dirs = kt.load_dirs(a.dirs)
    aff = [i for i, x in enumerate(dirs["groups"]) if x in kt.DEFAULT_AFFECT.split(",")]
    D, groups, names = dirs["D"], dirs["groups"], dirs["names"]
    M = kt.Metric("euclid")
    Du = D[aff] / np.linalg.norm(D[aff], axis=1, keepdims=True)          # unit steering directions (rows)
    QA = orth_basis(Du.T)                                                # h x 36
    DA = QA.T @ Du.T                                                     # 36 x 36, unit columns
    C = lambda ts: QA.T @ np.stack([g(t) for t in ts], 1)
    C_all, C_disc = C(valid), C(sp["disc"])
    gA = [groups[i] for i in aff]

    F = top_k(C_all, K)
    U = {"F": F, "F1": F[:, :1], "F_disc": top_k(C_disc, K),
         "F_Vtrain": top_k(C([t for t in valid if t[0] == "V"]), K),      # H-core (secondary): kind-specific F
         "F_Ntrain": top_k(C([t for t in valid if t[0] == "N"]), K)}
    A1, A2 = split_A(gA, np.random.default_rng(SEED["split_A"]))
    for nm, idx in (("F_A1", A1), ("F_A2", A2)):
        Q = orth_basis(DA[:, idx])
        U[nm] = Q @ top_k(Q.T @ C_all, K)
    for k, v in dirs["H"].items():
        U[k] = orth_basis(QA.T @ orth_basis(M.vec(v)))
    for k, gname in kt.CONTROL_GROUP.items():
        B = kt.group_basis(M, D, groups, gname)
        if B is not None:
            U[k] = orth_basis(QA.T @ B)
    train_capture = {k: captured(v, C_all) for k, v in U.items()}

    # ---- anchors for the 48 new tasks
    plan4 = json.load(open(a.plan4))
    t4 = sorted(plan4, key=lambda t: (t[0] != "V", int(t[1:])))
    side = {}
    for kind in ("V", "N"):
        ids = [t for t in t4 if t[0] == kind]
        r = np.random.default_rng(SEED["side"] + (kind == "N"))
        s = r.permutation([1] * (len(ids) // 2) + [2] * (len(ids) - len(ids) // 2))
        side.update({t: int(x) for t, x in zip(ids, s)})
    anchors = {}
    for t in t4:
        pool = A1 if side[t] == 1 else A2
        Us = [U["F"], U["H_VA_sun"], U[f"F_A{side[t]}"]]
        r = np.random.default_rng(SEED["anchors"] + int(t[1:]) + 1000 * (t[0] == "N"))
        sets = []
        while len(sets) < N_SETS:
            idx = np.sort(r.choice(pool, M_ANCH, replace=False))
            if all(cond_ok(DA[:, idx], u) for u in Us) and not any(np.array_equal(idx, s) for s in sets):
                sets.append(idx)
        anchors[t] = {"side": side[t], "sets": [s.tolist() for s in sets]}
    all_sets = [np.array(s) for t in t4 for s in anchors[t]["sets"]]

    # ---- random subspaces with the same anchor-conditioning criterion
    r = np.random.default_rng(SEED["rand"])
    rand, tried = [], 0
    while len(rand) < N_RAND:
        tried += 1
        u = orth(r.standard_normal((DA.shape[0], K)))
        if all(cond_ok(DA[:, s], u) for s in all_sets):
            rand.append(u)
    # ---- training-fit-matched rotations of F
    r = np.random.default_rng(SEED["fitm"])
    cF, fitm, fitm_cap = train_capture["F"], [], []
    while len(fitm) < N_FITM:
        Q = orth(np.concatenate([F, r.standard_normal((DA.shape[0], K))], 1))[:, K:]
        target = cF - FIT_TOL * r.uniform()               # training capture drawn uniformly in [cF - .05, cF]
        lo, hi = 0.0, np.pi / 2                           # largest angle with capture >= target
        for _ in range(40):
            mid = (lo + hi) / 2
            if captured(orth(np.cos(mid) * F + np.sin(mid) * Q), C_all) >= target:
                lo = mid
            else:
                hi = mid
        u = orth(np.cos(lo) * F + np.sin(lo) * Q)
        if all(cond_ok(DA[:, s], u) for s in all_sets):
            fitm.append(u)
            fitm_cap.append(captured(u, C_all))

    arr = {"DA": DA, "A1": A1, "A2": A2, "rand": np.stack(rand), "fitm": np.stack(fitm),
           **{f"U_{k}": v for k, v in U.items()}}
    np.savez(out / "frozen_v4.npz", **arr)
    meta = {"design": "00_研究計画/29_本実験設計_錨予測_v4.1_20261130.md", "seeds": SEED, "K": K, "m_anchor": M_ANCH,
            "n_sets": N_SETS, "kappa": KAPPA, "metric": "euclid", "train_tasks": valid, "disc_tasks": sp["disc"],
            "dir_names": [names[i] for i in aff], "dir_groups": gA,
            "A1": [names[aff[i]] for i in A1], "A2": [names[aff[i]] for i in A2],
            "train_capture": train_capture, "anchors": anchors, "rand_tried": tried, "rand_accept": N_RAND / tried,
            "fitm_capture_range": [float(min(fitm_cap)), float(max(fitm_cap))],
            "inputs": {"grad_dir": a.grad_dir, "dirs": a.dirs}}
    (out / "frozen_v4.json").write_text(json.dumps(meta, indent=1, default=float))
    h = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (out / "frozen_v4.npz", out / "frozen_v4.json")}
    (out / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in h.items()))
    print(json.dumps({"n_train": len(valid), "train_capture": train_capture, "A1": meta["A1"], "A2": meta["A2"],
                      "rand_accept": meta["rand_accept"], "fitm_capture_range": meta["fitm_capture_range"]},
                     default=float, indent=1))


if __name__ == "__main__":
    main()
