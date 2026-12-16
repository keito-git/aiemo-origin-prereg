#!/usr/bin/env python3
"""
build_confirm_v7_s3.py - emotion-label distributions of the v8 confirmatory subreddit texts and the S3 subset
(prereg v8 draft, S3; external review 9, section 9). No model is used.
For each of the 60 subreddits, the GoEmotions rater labels of its 100 texts (all rater rows of those comment ids in
goemotions_raw_all.csv; 27 emotions + neutral) are summed into a distribution. The S3 subset is the half (30) of
the subreddits whose distribution is closest (Jensen-Shannon distance, base 2) to the mean distribution of the 60.
Writes (never overwrites) /root/aiemo/data/confirm_v7/subreddit_emotion_dist.json and s3_labels.json.
Usage: python build_confirm_v7_s3.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

GO = Path("/root/aiemo/p3/data/goemotions")
OUT = Path("/root/aiemo/data/confirm_v7")


def js(p, q):
    m = (p + q) / 2
    kl = lambda a, b: float(np.sum(a[a > 0] * np.log2(a[a > 0] / b[a > 0])))
    return float(np.sqrt((kl(p, m) + kl(q, m)) / 2))


def main() -> None:
    o1, o2 = OUT / "subreddit_emotion_dist.json", OUT / "s3_labels.json"
    assert not o1.exists() and not o2.exists(), "output exists; refusing to overwrite"
    S = pd.read_csv(OUT / "subreddit_confirm_v7.csv")
    raw = pd.read_csv(GO / "goemotions_raw_all.csv")
    emo_cols = [c for c in raw.columns if c not in ("text", "id", "author", "subreddit", "link_id", "parent_id",
                                                    "created_utc", "rater_id", "example_very_unclear")]
    assert len(emo_cols) == 28, emo_cols
    raw = raw[raw["text"].isin(set(S["text"]))]
    dist = {}
    for lab, g in S.groupby("label"):
        rows = raw[raw["text"].isin(set(g["text"])) & (raw["subreddit"] == lab)]
        v = rows[emo_cols].sum().to_numpy(float)
        dist[lab] = v / v.sum()
    mean = np.mean(list(dist.values()), 0)
    d = {k: js(v, mean) for k, v in dist.items()}
    keep = sorted(sorted(d, key=d.get)[:len(d) // 2])
    o1.write_text(json.dumps({"emotions": emo_cols, "mean": mean.round(5).tolist(),
                              "dist": {k: v.round(5).tolist() for k, v in dist.items()},
                              "js_to_mean": {k: round(v, 4) for k, v in d.items()}}, indent=1))
    o2.write_text(json.dumps({"rule": "30 of 60 subreddits closest (JS distance) to the mean emotion distribution",
                              "labels": keep}, indent=1))
    print("js median", round(float(np.median(list(d.values()))), 3), "kept max", round(max(d[k] for k in keep), 3))
    top = sorted(zip(emo_cols, mean), key=lambda x: -x[1])[:6]
    print("mean top", [(e, round(float(p), 3)) for e, p in top])


if __name__ == "__main__":
    main()
