#!/usr/bin/env python3
"""
build_topics_subreddit.py - topic categories from the same corpus as the emotion texts (external review 8, §6).
GoEmotions comments are labelled by subreddit. Unique comments (by id) are taken from goemotions_raw_all.csv,
comments whose text is in the emotion file (goemotions_single_sub400.csv) are removed so that emotion and topic
directions use disjoint texts, and every subreddit with >= N comments left contributes N comments (seed 20270101).
Writes /root/aiemo/data/topics/topics_subreddit_sub<N>.csv (text,label) and a .summary.json.
Usage: python build_topics_subreddit.py [N]  (N = 150: 68 subreddits; only 8 have >= 200 disjoint comments)
"""
import json
import sys
from pathlib import Path

import pandas as pd

RAW = "/root/aiemo/p3/data/goemotions/goemotions_raw_all.csv"
EMO = "/root/aiemo/p3/data/goemotions/goemotions_single_sub400.csv"
OUT_DIR = Path("/root/aiemo/data/topics")


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    OUT = OUT_DIR / f"topics_subreddit_sub{n}.csv"
    assert not OUT.exists(), f"{OUT} exists; refusing to overwrite"
    raw = pd.read_csv(RAW, usecols=["text", "id", "subreddit"]).drop_duplicates("id")
    emo = set(pd.read_csv(EMO)["text"])
    pool = raw[~raw["text"].isin(emo)].drop_duplicates("text")
    vc = pool["subreddit"].value_counts()
    keep = sorted(vc[vc >= n].index)
    rows = pd.concat([pool[pool["subreddit"] == s].sample(n, random_state=20270101) for s in keep])
    rows = rows.rename(columns={"subreddit": "label"})[["text", "label"]]
    rows.to_csv(OUT, index=False)
    words = rows["text"].str.split().str.len()
    OUT.with_suffix(".summary.json").write_text(json.dumps(
        {"n_per_label": n, "labels": keep, "n_labels": len(keep), "n_rows": len(rows),
         "unique_comments": int(len(raw)), "after_removing_emotion_texts": int(len(pool)),
         "mean_words": round(float(words.mean()), 2)}, indent=1))
    print(len(keep), keep, len(rows), round(float(words.mean()), 2))


if __name__ == "__main__":
    main()
