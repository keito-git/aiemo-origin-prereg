"""Download a HF snapshot; the token is read from a tmpfs file that is deleted at once (never on disk)."""
import os, sys
from huggingface_hub import snapshot_download
tf = sys.argv[3]
tok = open(tf).read().strip(); os.remove(tf)
print(snapshot_download(sys.argv[1], revision=sys.argv[2], token=tok), flush=True)
