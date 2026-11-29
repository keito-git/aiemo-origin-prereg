import json, glob, numpy as np, sys
out = {}
for f in sorted(glob.glob(sys.argv[1] + "/eff_*_calib.json")):
    d = json.load(open(f)); t = d["task"]
    y, ye, yo = map(np.asarray, (d["y"], d["y_even"], d["y_odd"]))
    fo = np.asarray(d["first_order"])
    nv = np.var(ye - yo, ddof=1) / 4
    tau = float(np.sqrt(nv / max(np.var(y, ddof=1) - nv, 1e-12)))
    r = float(np.corrcoef(fo, y)[0, 1])
    b = np.polyfit(fo, y, 1); res = y - np.polyval(b, fo)
    out[t] = {"tau": tau, "r_first_order": r, "sd_y": float(np.std(y, ddof=1)),
              "resid_sd_over_sd_y": float(np.std(res, ddof=2) / np.std(y, ddof=1)),
              "r_even_odd": float(np.corrcoef(ye, yo)[0, 1])}
taus = [v["tau"] for v in out.values()]; rs = [v["r_first_order"] for v in out.values()]
out["_summary"] = {"tau_median": float(np.median(taus)), "tau_max": float(max(taus)),
                   "r_first_order_median": float(np.median(rs)), "r_first_order_min": float(min(rs)),
                   "resid_sd_median": float(np.median([v["resid_sd_over_sd_y"] for k, v in out.items() if k[0] != "_"]))}
json.dump(out, open(sys.argv[1] + "/calib_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
