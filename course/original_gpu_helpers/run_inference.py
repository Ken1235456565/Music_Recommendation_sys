import sys, json, math, torch
import torch.multiprocessing as mp
from sentiment_worker import _sentiment_worker

def run_sentiment_multi_gpu(texts, model_name, batch_size, n_gpus):
    shard_size  = math.ceil(len(texts) / n_gpus)
    shards      = [texts[i*shard_size:(i+1)*shard_size] for i in range(n_gpus)]
    shards      = [s for s in shards if s]
    actual_gpus = len(shards)

    result_queue = mp.Queue()
    processes    = []
    for gpu_id, shard in enumerate(shards):
        p = mp.Process(
            target=_sentiment_worker,
            args=(gpu_id, shard, result_queue, model_name, batch_size),
        )
        p.start()
        processes.append(p)

    results = {}
    for _ in range(actual_gpus):
        gpu_id, preds = result_queue.get()
        if isinstance(preds, Exception):
            raise RuntimeError(f"GPU {gpu_id} worker failed: {preds}")
        results[gpu_id] = preds

    for p in processes:
        p.join()

    raw_preds = []
    for i in range(actual_gpus):
        raw_preds.extend(results[i])
    return raw_preds

if __name__ == "__main__":
    input_path  = sys.argv[1]   # texts JSON
    output_path = sys.argv[2]   # preds JSON
    model_name  = sys.argv[3]
    batch_size  = int(sys.argv[4])
    n_gpus      = int(sys.argv[5])

    with open(input_path) as f:
        texts = json.load(f)

    preds = run_sentiment_multi_gpu(texts, model_name, batch_size, n_gpus)
    with open(output_path, "w") as f:
        json.dump(preds, f)
