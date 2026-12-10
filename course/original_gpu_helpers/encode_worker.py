import time
import torch
from typing import List
import torch.multiprocessing as mp


def _encode_shard(rank: int, texts_shard: List[str],
                  precision: str, batch_size: int,
                  result_queue: mp.Queue, model_name: str) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=str(device))

    if precision != "fp32":
        model = model.half() if precision == "fp16" else model.to(torch.bfloat16)

    t0 = time.perf_counter()
    embs = model.encode(
        texts_shard,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_tensor=True,
        normalize_embeddings=True,
        device=str(device),
    )
    encode_sec = time.perf_counter() - t0

    embs_np  = embs.cpu().float().numpy()
    peak_mem = torch.cuda.max_memory_allocated(device) / 1e9

    result_queue.put((rank, embs_np, encode_sec, peak_mem))
