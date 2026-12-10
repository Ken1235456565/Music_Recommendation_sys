"""Bind an evaluated base index to its corpus, model and encoding configuration."""
import argparse
import json
from pathlib import Path
from replay.common import file_hash,save_json

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--evaluation",type=Path,required=True);p.add_argument("--model-manifest",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    import numpy as np
    config=json.loads((a.evaluation/"config.json").read_text())
    model=json.loads(a.model_manifest.read_text())
    frozen=json.loads((a.data/"freeze_manifest.json").read_text())
    corpus=a.data/"corpus.jsonl"
    if file_hash(a.data/"freeze_manifest.json")!=config["freeze_manifest_sha256"]:raise ValueError("Wrong evaluation data")
    if file_hash(corpus)!=frozen["frozen_hashes"]["corpus.jsonl"]:raise ValueError("Changed frozen corpus")
    if model["revision"]!=config["model_revision"]:raise ValueError("Wrong model revision")
    embeddings=a.evaluation/"base_doc_embeddings.npy"
    array=np.load(embeddings,allow_pickle=False)
    manifest={"corpus_path":str(corpus.resolve()),"corpus_sha256":file_hash(corpus),"embedding_path":str(embeddings.resolve()),"embedding_sha256":file_hash(embeddings),
              "model_manifest_path":str(a.model_manifest.resolve()),"model_revision":model["revision"],"max_sequence_length":config["max_sequence_length"],"shape":list(array.shape),
              "normalization":"L2","index_scope":"Held-out metadata only; base model FP32"}
    save_json(a.output,manifest);print(json.dumps(manifest))

if __name__=="__main__":main()
