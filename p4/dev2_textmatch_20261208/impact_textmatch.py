"""Deviation 2 impact check (prereg v2 §6.6): how much did the old text matching (find)
change the published vad-ext directions of OLMo and Qwen?

For each (model, data) part: encode all texts with the OLD positions (reproduces the published
run), re-encode only the texts whose position changes under the NEW rule (rfind, stripped
fallback), refit ridge at the published lambda, and report
  cos(old refit, published)  -- validates the refit (should be ~1)
  cos(new refit, old refit)  -- the impact of the matching error.
"""
import importlib.util, json, sys
import numpy as np

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

sys.path.insert(0, "/root/aiemo/p3/code")
OLD = load_mod("p4d_old", "/root/aiemo/p4/naming_v3/p4_directions.py")       # pre-deviation-2 matcher (find)
NEW = load_mod("p4d_new", "/root/aiemo/p4/main_llama_v1/p4_directions.py")   # deviation-2 matcher

NRC = "/root/aiemo/p3/data/nrc/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt"
EB = "/root/aiemo/p3/data/emobank/emobank.csv"
JOBS = {
    "olmo": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84", 6,
             "/root/aiemo/results/p4_main_olmo_v1/p3k_dirs_L6",
             [("nrc", NRC, "nrc", "vad_nrc_L6.npz")]),
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", 6,
             "/root/aiemo/results/p4_naming_v3_qwen/stage0/p3k_dirs_L6",
             [("nrc", NRC, "nrc", "vad_nrc_L6.npz"), ("emobank", EB, "emobank", "vad_emobank_L6.npz")]),
}

def ridge_fixed(X, y, lam):
    """Same estimator as ridge_cv's final fit (centered X, penalty lam), via the normal equations."""
    Xc, yc = X - X.mean(0), y - y.mean()
    return np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ yc)

def unit(v):
    return v / np.linalg.norm(v)

out = {}
for m, (mid, rev, L, ddir, parts) in JOBS.items():
    tok, model = NEW.load(mid, rev)
    for name, path, fmt, fname in parts:
        pub = np.load(f"{ddir}/{fname}", allow_pickle=True)
        meta = json.loads(str(pub["meta"]))
        texts, Y = NEW.read_ratings(path, fmt, ["V", "A"], None, None)
        texts = [meta["template"].format(text=t) for t in texts]
        assert len(texts) == meta["n"], (len(texts), meta["n"])
        changed = [i for i, t in enumerate(texts)
                   if OLD._find_text_last_token_pos_offset(tok, t) != NEW._find_text_last_token_pos_offset(tok, t)]
        X_old = OLD.hidden_chat(tok, model, texts, L).astype(np.float64)
        X_new = X_old.copy()
        if changed:
            X_new[changed] = NEW.hidden_chat(tok, model, [texts[i] for i in changed], L).astype(np.float64)
        res = {"n": len(texts), "n_changed": len(changed), "changed_texts": [texts[i] for i in changed]}
        names = [str(s) for s in pub["names"]]
        for j, d in enumerate(["V", "A"]):
            lam = meta["fit"][d]["lambda"]
            c_old, c_new = unit(ridge_fixed(X_old, Y[:, j], lam)), unit(ridge_fixed(X_new, Y[:, j], lam))
            published = unit(pub["D"][names.index(f"{name}_{d}")])
            res[d] = {"lambda": lam, "cos_oldrefit_published": float(c_old @ published),
                      "cos_new_old": float(c_new @ c_old), "cos_new_published": float(c_new @ published)}
        out[f"{m}_{name}"] = res
        print(m, name, json.dumps({k: v for k, v in res.items() if k != "changed_texts"}), flush=True)
    del model
    import torch; torch.cuda.empty_cache()
json.dump(out, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
print("IMPACT_DONE")
