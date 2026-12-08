"""Compare the old (find, verbatim) and new (rfind, then stripped) text matching
in the direction chat prompt for every stimulus text, for Qwen, OLMo and Llama."""
import csv, json, sys
from transformers import AutoTokenizer

MODELS = {
    "qwen": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "olmo": ("allenai/OLMo-2-1124-7B-Instruct", "470b1fba1ae01581f270116362ee4aa1b97f4c84"),
    "llama": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
}

def csv_col(path, col):
    return [r[col] for r in csv.DictReader(open(path, encoding="utf-8"))]

def json_strings(o, out):
    if isinstance(o, str):
        out.append(o)
    elif isinstance(o, dict):
        for v in o.values():
            json_strings(v, out)
    elif isinstance(o, list):
        for v in o:
            json_strings(v, out)

texts = {}
texts["goemotions_raw"] = csv_col("/root/aiemo/p3/data/goemotions/goemotions_raw_all.csv", "text")
texts["goemotions_sub400"] = csv_col("/root/aiemo/p3/data/goemotions/goemotions_single_sub400.csv", "text")
eb = list(csv.DictReader(open("/root/aiemo/p3/data/emobank/emobank.csv", encoding="utf-8")))
texts["emobank"] = [r["text"] for r in eb]
nrc = "/root/aiemo/p3/data/nrc/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt"
texts["nrc"] = [ln.split("\t")[0] for ln in open(nrc, encoding="utf-8").read().splitlines()[1:] if ln.strip()]
for name, p in [("contrasts", "/root/aiemo/p3/code/contrasts_v1.json"),
                ("olmo_stimuli_v3", "/root/aiemo/results/p4_main_olmo_v1/stimuli_v3.json"),
                ("D_stimuli", "/root/aiemo/p4/naming_v3/D_desirability_stimuli_v1.json")]:
    s = []
    json_strings(json.load(open(p, encoding="utf-8")), s)
    texts[name] = [t for t in s if t.strip()]

report = {}
for m, (mid, rev) in MODELS.items():
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True)
    rep = {}
    for src, ts in texts.items():
        same = differ = old_fail_new_ok = new_fail = 0
        ex = []
        for t in ts:
            p = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=False)
            old = p.find(t)
            new_t = t
            new = p.rfind(t)
            if new < 0:
                new_t = t.strip()
                new = p.rfind(new_t) if new_t else -1
            if new < 0:
                new_fail += 1
            elif old < 0:
                old_fail_new_ok += 1
            elif old == new and new_t == t:
                same += 1
            else:
                differ += 1
                if len(ex) < 5:
                    ex.append(t)
        rep[src] = dict(n=len(ts), same=same, differ=differ, old_fail_new_ok=old_fail_new_ok, new_fail=new_fail, differ_examples=ex)
        print(m, src, rep[src], flush=True)
    report[m] = rep
json.dump(report, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
