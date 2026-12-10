"""Read-only inventory for original local model/data/run folders; no uploads."""
import argparse
import json
from pathlib import Path
from replay.common import file_hash,save_json

def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if not a.root.is_dir():raise ValueError("Provide an existing asset directory")
    records=[]
    for f in sorted(a.root.rglob("*")):
        if not f.is_file() or f.is_symlink() or any(x in {".git",".venv","node_modules",".cache"} for x in f.parts):continue
        kind=None
        if f.suffix in {".safetensors",".pt",".pth",".ckpt"} or f.name=="pytorch_model.bin":kind="model_weights"
        elif f.suffix in {".parquet",".gz"}:kind="data_or_data_archive"
        elif f.suffix in {".log",".out",".err",".csv"}:kind="run_or_table_record"
        elif f.name in {"config.json","modules.json","tokenizer.json","tokenizer_config.json","sentence_bert_config.json","config_sentence_transformers.json"}:kind="model_configuration"
        if kind:records.append({"path":str(f.resolve()),"relative_path":str(f.relative_to(a.root)),"kind":kind,"bytes":f.stat().st_size,"sha256":file_hash(f)})
    candidates=sorted({str(Path(r["path"]).parent) for r in records if r["kind"]=="model_weights"})
    report={"root":str(a.root.resolve()),"files":records,"checkpoint_candidate_directories":candidates,
            "model_weights_found":sum(r["kind"]=="model_weights" for r in records),"data_files_found":sum(r["kind"]=="data_or_data_archive" for r in records),
            "policy":"Read-only, no file modification, no upload, no raw log contents printed. User need only supply the folder; hashes and manifests are generated automatically."}
    save_json(a.output,report);print(json.dumps({k:v for k,v in report.items() if k!="files"}))

if __name__=="__main__":main()
