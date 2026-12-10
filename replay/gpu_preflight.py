"""Record local CUDA availability. This command never schedules GPU jobs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from replay.common import cap_threads,save_json
cap_threads()

def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    import torch
    available=torch.cuda.is_available()
    report={"status":"AVAILABLE" if available else "BLOCKED", "cuda_available":available,"torch_version":torch.__version__,
            "torch_cuda_version":torch.version.cuda,"cuda_devices":[],"gpu_jobs_started":0,"cost_incurred_by_this_command":0}
    if available:
        for i in range(torch.cuda.device_count()):
            prop=torch.cuda.get_device_properties(i)
            report["cuda_devices"].append({"index":i,"name":prop.name,"capability":list(torch.cuda.get_device_capability(i)),"total_memory_bytes":prop.total_memory})
    if shutil.which("nvidia-smi"):
        for key,args in (("nvidia_smi",["nvidia-smi"]),("gpu_topology",["nvidia-smi","topo","-m"])):
            r=subprocess.run(args,capture_output=True,text=True)
            report[key]={"returncode":r.returncode,"stdout":r.stdout,"stderr":r.stderr}
    if not available:report["required_input"]="Access to an already authorized CUDA environment and explicit resource/cost boundary; original data/checkpoint hashes and run provenance"
    save_json(a.output,report);print(json.dumps(report))
    if not available:raise SystemExit(2)

if __name__=="__main__":main()
