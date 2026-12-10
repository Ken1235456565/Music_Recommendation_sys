# -*- coding: utf-8 -*-
from __future__ import annotations
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def _mean_pool(last_hidden_state, attention_mask):
    mask   = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    count  = mask.sum(dim=1).clamp(min=1e-9)
    return summed / count


def gpu_encode_fast(texts, st_model, batch_size=256, max_length=256,
                    normalize=True, device=None, dataloader_workers=2,
                    desc="encode"):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    transformer_module = st_model[0]
    tokenizer          = transformer_module.tokenizer
    transformer        = transformer_module.auto_model
    transformer.eval().to(device)

    t_tok = time.perf_counter()
    print(f"  [{desc}] tokenizing {len(texts):,} texts (CPU, one-shot) ...")
    encoded = tokenizer(texts, padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
    input_ids, attention_mask = encoded["input_ids"], encoded["attention_mask"]
    print(f"  [{desc}] tokenize done in {time.perf_counter()-t_tok:.2f}s  "
          f"shape: {input_ids.shape}")

    loader = DataLoader(
        TensorDataset(input_ids, attention_mask),
        batch_size=batch_size,
        pin_memory=(device.type == "cuda"),
        num_workers=dataloader_workers,
        shuffle=False,
    )

    all_embeddings = []
    t_inf = time.perf_counter()
    with torch.no_grad():
        for batch_ids, batch_mask in loader:
            batch_ids  = batch_ids.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True)
            outputs    = transformer(input_ids=batch_ids, attention_mask=batch_mask)
            all_embeddings.append(_mean_pool(outputs.last_hidden_state, batch_mask))
    embeddings = torch.cat(all_embeddings, dim=0)
    print(f"  [{desc}] inference done in {time.perf_counter()-t_inf:.2f}s  "
          f"throughput: {len(texts)/(time.perf_counter()-t_inf):.0f} texts/s")
    if normalize:
        embeddings = F.normalize(embeddings, p=2, dim=1)
    return embeddings


def gpu_encode_fast_precision(texts, st_model, precision="fp32",
                               batch_size=256, max_length=256, normalize=True,
                               device=None, dataloader_workers=2, desc="encode"):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    transformer_module = st_model[0]
    tokenizer          = transformer_module.tokenizer
    transformer        = transformer_module.auto_model
    if precision == "fp16":
        transformer = transformer.half()
    elif precision == "bf16":
        transformer = transformer.to(torch.bfloat16)
    transformer.eval().to(device)

    encoded = tokenizer(texts, padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
    input_ids, attention_mask = encoded["input_ids"], encoded["attention_mask"]
    loader = DataLoader(
        TensorDataset(input_ids, attention_mask),
        batch_size=batch_size,
        pin_memory=(device.type == "cuda"),
        num_workers=dataloader_workers,
        shuffle=False,
    )
    all_embeddings = []
    with torch.no_grad():
        for batch_ids, batch_mask in loader:
            batch_ids  = batch_ids.to(device, non_blocking=True)
            batch_mask = batch_mask.to(device, non_blocking=True)
            outputs    = transformer(input_ids=batch_ids, attention_mask=batch_mask)
            all_embeddings.append(
                _mean_pool(outputs.last_hidden_state.float(), batch_mask.float())
            )
    embeddings = torch.cat(all_embeddings, dim=0).float()
    if normalize:
        embeddings = F.normalize(embeddings, p=2, dim=1)
    return embeddings
