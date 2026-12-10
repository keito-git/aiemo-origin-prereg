#!/usr/bin/env bash
export PIP_CONFIG_FILE=/dev/null
python3 -m virtualenv -q --clear /root/aiemo/venv || exit 1
/root/aiemo/venv/bin/pip install -q --upgrade pip || exit 1
/root/aiemo/venv/bin/pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 || exit 1
/root/aiemo/venv/bin/pip install -q transformers==4.57.6 accelerate safetensors numpy scipy pandas scikit-learn huggingface_hub tqdm || exit 1
/root/aiemo/venv/bin/pip freeze > /root/aiemo/logs/venv_freeze.txt
