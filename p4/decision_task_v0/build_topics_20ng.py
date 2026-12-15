#!/usr/bin/env python3
"""
build_topics_20ng.py - non-emotion semantic categories for the stage 6 pilot (external review 7, section 6).
20 Newsgroups (SetFit/20_newsgroups train+test jsonl). Each post -> its first 1-2 sentences that give 8-40 words
(the GoEmotions sub400 length range); texts with an emotion word (emotion_words_p3k.txt), a URL, an e-mail address
or quoted lines are dropped. 400 texts per category (seed 20261227), 20 categories. Writes topics_20ng_sub400.csv
(text,label) next to the input files. Deterministic.
Usage: python build_topics_20ng.py <dir with 20ng_train.jsonl / 20ng_test.jsonl>
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
N_PER = 400


def first_chunk(t: str) -> str | None:
    lines = [ln for ln in t.splitlines() if not ln.lstrip().startswith((">", "|", "In article", "Subject", "From"))]
    t = re.sub(r"\s+", " ", " ".join(lines)).strip()
    sents = re.split(r"(?<=[.!?])\s+", t)
    out = []
    for s in sents:
        out.append(s)
        n = len(" ".join(out).split())
        if n >= 8:
            break
    chunk = " ".join(out)
    n = len(chunk.split())
    return chunk if 8 <= n <= 40 else None


def main() -> None:
    d = Path(sys.argv[1])
    words = {w.strip().lower() for w in (HERE / "emotion_words_p3k.txt").read_text().split() if w.strip()}
    by = {}
    for f in ("20ng_train.jsonl", "20ng_test.jsonl"):
        for line in open(d / f, encoding="utf-8"):
            r = json.loads(line)
            c = first_chunk(r["text"])
            if c is None or re.search(r"https?:|www\.|@|\S+\.(com|edu|org)", c):
                continue
            if any(w in words for w in re.findall(r"[a-z]+", c.lower())):
                continue
            by.setdefault(r["label_text"], []).append(c)
    rng = np.random.default_rng(20261227)
    rows = []
    for lab in sorted(by):
        texts = sorted(set(by[lab]))
        assert len(texts) >= N_PER, (lab, len(texts))
        rows += [(texts[i], lab) for i in sorted(rng.choice(len(texts), N_PER, replace=False))]
        print(lab, len(texts))
    with open(d / "topics_20ng_sub400.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text", "label"]); w.writerows(rows)
    print(len(rows), "rows; mean words", np.mean([len(t.split()) for t, _ in rows]).round(1))


if __name__ == "__main__":
    main()
