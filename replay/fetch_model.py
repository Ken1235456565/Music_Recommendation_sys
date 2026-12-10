"""Pin and download public base-model weights without executing remote code."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from replay.common import file_hash, save_json

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    p.add_argument("--revision",help="Exact Hugging Face model commit to reproduce a recorded run")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    os.environ["HF_HOME"]=str(a.output/"cache")
    os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
    from huggingface_hub import HfApi,snapshot_download
    name="sentence-transformers/all-MiniLM-L6-v2"
    info=HfApi(token=False).model_info(name,revision=a.revision)
    allowed=["model.safetensors","*.json","vocab.txt","1_Pooling/*","2_Normalize/*","README.md"]
    snapshot=Path(snapshot_download(name,revision=info.sha,allow_patterns=allowed,cache_dir=a.output/"cache",token=False))
    hashes={str(f.relative_to(snapshot)):file_hash(f) for f in sorted(snapshot.rglob("*")) if f.is_file()}
    receipt={"model_id":name,"revision":info.sha,"snapshot_path":str(snapshot.resolve()),"files_sha256":hashes,
             "remote_code":False,"kind":"Public base model, not recovered original fine-tuned course weights"}
    save_json(a.output/"base_model_manifest.json",receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!="files_sha256"}))

if __name__=="__main__":main()
