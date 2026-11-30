# Exploratory (not preregistered): does a shared cross-task effect profile explain F's advantage?
import json, sys, numpy as np
d = sys.argv[1]; fz = sys.argv[2]
P = json.load(open(fz + "/predictions_v4.json")); meta = json.load(open(sys.argv[3]))
Y = {}
for t in P["valid"]:
    y = np.full(36, np.nan)
    for m in "AB":
        j = json.load(open(f"{d}/eff_{t}_{m}.json")); y[j["dir_index"]] = j["y"]
    Y[t] = y
zc = lambda p, y: np.arctanh(np.clip(np.corrcoef(p, y)[0, 1], -.999, .999))
res = {}
for t in P["valid"]:
    others = np.stack([Y[s] / np.std(Y[s]) for s in P["valid"] if s != t and s[0] == t[0]])  # same kind
    prof = others.mean(0)
    tm = [int(i) for i in P["pred"][t]["targets_main"]]
    zs = []
    for s in meta["anchors"][t]["sets"]:
        s = [int(i) for i in s]
        X = np.c_[prof[s]]; c = np.linalg.lstsq(X, Y[t][s], rcond=None)[0]
        zs.append(zc(prof[tm] * c[0], Y[t][tm]))
    res[t] = float(np.mean(zs))
v = np.array([res[t] for t in res if t[0] == "V"]); n = np.array([res[t] for t in res if t[0] == "N"])
print("common profile (same kind, leave-one-out) mean z: V %.3f  N %.3f  S %.3f" % (v.mean(), n.mean(), (v.mean() + n.mean()) / 2))
# how much of y lies in F's span vs shared profile: mean pairwise corr of effects across tasks
C = np.corrcoef(np.stack([Y[t] for t in P["valid"]]))
iu = np.triu_indices(len(C), 1); print("mean |corr| of effect profiles across tasks %.3f, mean corr %.3f" % (np.abs(C[iu]).mean(), C[iu].mean()))
