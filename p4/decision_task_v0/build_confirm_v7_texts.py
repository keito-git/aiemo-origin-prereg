#!/usr/bin/env python3
"""
build_confirm_v7_texts.py - text sets for the v7 confirmatory run (draft prereg v7, section 3.3). No model is used.
None of these texts was used in any pilot.
  E  emotions: goemotions_single_confirm_v5.csv (disjoint from the pilot sub400 file), minus texts that were used
     as stage 7 subreddit texts; every emotion with >= 100 such texts, 100 texts each (seed 20270201)
  S  subreddits of the same GoEmotions corpus that were NOT used in the pilot (topics_subreddit_sub150.csv); unique
     comments (by id, then by text) that are in none of sub400, confirm_v5 and the pilot subreddit file; of the
     subreddits with >= 100 such comments, 60 are chosen (seed 20270203), 100 comments each (seed 20270201)
  T  20 Newsgroups, same extraction rule as build_topics_20ng.py, texts not in topics_20ng_sub400.csv; every
     category with >= 100 such texts, 100 per category (seed 20270201)
Writes (never overwrites) /root/aiemo/data/confirm_v7/{emotion,subreddit,20ng}_confirm_v7.csv (text,label) and
summary.json.
Usage: python build_confirm_v7_texts.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from build_topics_20ng import HERE, first_chunk

GO = Path("/root/aiemo/p3/data/goemotions")
TOP = Path("/root/aiemo/data/topics")
OUT = Path("/root/aiemo/data/confirm_v7")
N, N_SUB = 100, 60


def sample(df: pd.DataFrame, labels: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for lab in labels:
        texts = sorted(df.loc[df["label"] == lab, "text"].unique())
        parts.append(pd.DataFrame({"text": [texts[i] for i in sorted(rng.choice(len(texts), N, replace=False))],
                                   "label": lab}))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {k: OUT / f"{k}_confirm_v7.csv" for k in ("emotion", "subreddit", "20ng")}
    for p in paths.values():
        assert not p.exists(), f"{p} exists; refusing to overwrite"
    summ = {"n_per_label": N}

    # texts used in any pilot (emotion sub400, stage 7 subreddits, stage 6/7 20NG)
    sub400 = set(pd.read_csv(GO / "goemotions_single_sub400.csv")["text"])
    pilot_s = pd.read_csv(TOP / "topics_subreddit_sub150.csv")
    pilot_t = set(pd.read_csv(TOP / "topics_20ng_sub400.csv")["text"])
    pilot_all = sub400 | set(pilot_s["text"]) | pilot_t

    # E (confirm_v5 texts that also appear in the pilot subreddit file are removed first)
    conf = pd.read_csv(GO / "goemotions_single_confirm_v5.csv")
    n_conf = len(conf)
    conf = conf[(conf["label"] != "neutral") & ~conf["text"].isin(pilot_all)]
    summ["emotion_removed_pilot_overlap"] = int(n_conf - len(conf) - int((pd.read_csv(GO / "goemotions_single_confirm_v5.csv")["label"] == "neutral").sum()))
    vc = conf["label"].value_counts()
    elabs = sorted(vc[vc >= N].index)
    E = sample(conf, elabs, 20270201)
    summ["emotion"] = {"labels": elabs, "excluded_lt_n": sorted(vc[vc < N].index)}

    # S
    used = sub400 | set(pd.read_csv(GO / "goemotions_single_confirm_v5.csv")["text"]) | set(pilot_s["text"])
    raw = pd.read_csv(GO / "goemotions_raw_all.csv", usecols=["text", "id", "subreddit"]).drop_duplicates("id")
    pool = raw[~raw["text"].isin(used) & ~raw["subreddit"].isin(set(pilot_s["label"]))].drop_duplicates("text")
    pool = pool.rename(columns={"subreddit": "label"})
    svc = pool["label"].value_counts()
    elig = sorted(svc[svc >= N].index)
    slabs = sorted(np.random.default_rng(20270203).choice(elig, N_SUB, replace=False).tolist())
    S = sample(pool, slabs, 20270201)
    summ["subreddit"] = {"eligible": len(elig), "labels": slabs}

    # T
    words = {w.strip().lower() for w in (HERE / "emotion_words_p3k.txt").read_text().split() if w.strip()}
    by = []
    for f in ("20ng_train.jsonl", "20ng_test.jsonl"):
        for line in open(TOP / f, encoding="utf-8"):
            r = json.loads(line)
            c = first_chunk(r["text"])
            if c is None or c in pilot_t or re.search(r"https?:|www\.|@|\S+\.(com|edu|org)", c):
                continue
            if any(w in words for w in re.findall(r"[a-z]+", c.lower())):
                continue
            by.append((c, r["label_text"]))
    tpool = pd.DataFrame(by, columns=["text", "label"])
    tvc = tpool.drop_duplicates(["text", "label"])["label"].value_counts()
    tlabs = sorted(tvc[tvc >= N].index)
    T = sample(tpool, tlabs, 20270201)
    summ["20ng"] = {"labels": tlabs, "excluded_lt_n": {k: int(v) for k, v in tvc[tvc < N].items()}}

    # disjointness checks
    sets = {"E": set(E["text"]), "S": set(S["text"]), "T": set(T["text"])}
    for k, s in sets.items():
        assert not (s & pilot_all), f"{k} overlaps pilot texts"
    assert not (sets["E"] & sets["S"]) and not (sets["E"] & sets["T"]) and not (sets["S"] & sets["T"])
    for name, df in (("emotion", E), ("subreddit", S), ("20ng", T)):
        df.to_csv(paths[name], index=False)
        summ[name].update({"n_labels": int(df["label"].nunique()), "n_rows": len(df),
                           "mean_words": round(float(df["text"].str.split().str.len().mean()), 2)})
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: {kk: v for kk, v in d.items() if kk != "labels"} if isinstance(d, dict) else d
                      for k, d in summ.items()}, indent=1))


if __name__ == "__main__":
    main()
