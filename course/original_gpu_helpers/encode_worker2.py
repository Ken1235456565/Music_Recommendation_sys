import time
import torch
from typing import List
import torch.multiprocessing as mp


def _encode_shard(rank, texts_shard, precision, batch_size, result_queue, model_name):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    from sentence_transformers import SentenceTransformer
    from gpu_encode_refactor import gpu_encode_fast_precision

    model = SentenceTransformer(model_name, device=str(device))

    t0 = time.perf_counter()
    embs = gpu_encode_fast_precision(
        texts_shard, model,
        precision=precision,
        batch_size=batch_size,
        normalize=True,
        device=device,
    )
    encode_sec = time.perf_counter() - t0

    embs_np  = embs.cpu().numpy()
    peak_mem = torch.cuda.max_memory_allocated(device) / 1e9
    result_queue.put((rank, embs_np, encode_sec, peak_mem))