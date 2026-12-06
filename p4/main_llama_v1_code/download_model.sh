#!/usr/bin/env bash
# Download Llama-3.1-8B-Instruct at the pinned revision into the default HF cache.
# The model is gated: pass the token only inline, never write it to disk, e.g.
#   HF_TOKEN='hf_...' bash /root/aiemo/p4/main_llama_v1/download_model.sh
# (in an ssh command line, not in any file, shell profile or env file).
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN inline for this command only}"
/root/aiemo/venv/bin/python -u - <<'PY'
import os
from huggingface_hub import snapshot_download
p = snapshot_download(
    "meta-llama/Llama-3.1-8B-Instruct",
    revision="0e9e39f249a16976918f6564b8830bc894c89659",
    token=os.environ["HF_TOKEN"],
    allow_patterns=["*.json", "*.safetensors", "tokenizer*"],  # skip original/*.pth
)
print("downloaded to", p)
PY
# Offline sanity check: tokenizer and config load without the token.
HF_HUB_OFFLINE=1 env -u HF_TOKEN /root/aiemo/venv/bin/python -u - <<'PY'
from transformers import AutoTokenizer, AutoConfig
m, r = "meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"
c = AutoConfig.from_pretrained(m, revision=r, local_files_only=True)
assert c.hidden_size == 4096 and c.num_hidden_layers == 32, (c.hidden_size, c.num_hidden_layers)
t = AutoTokenizer.from_pretrained(m, revision=r, local_files_only=True)
print("config/tokenizer OK; bos =", t.bos_token)
PY
