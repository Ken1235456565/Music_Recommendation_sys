import torch
from transformers import pipeline as hf_pipeline, AutoTokenizer, AutoModelForSequenceClassification

def _sentiment_worker(gpu_id, texts_shard, result_queue, model_name, batch_size):
    try:
        device = torch.device(f"cuda:{gpu_id}")
        tok = AutoTokenizer.from_pretrained(model_name)
        mdl = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            use_safetensors=True,
        ).to(device)
        pipe = hf_pipeline(
            "text-classification", model=mdl, tokenizer=tok,
            top_k=None, truncation=True, max_length=128, device=gpu_id,
        )
        preds = []
        for i in range(0, len(texts_shard), batch_size):
            batch = texts_shard[i : i + batch_size]
            preds.extend(pipe(batch, batch_size=batch_size))
        result_queue.put((gpu_id, preds))
    except Exception as e:
        result_queue.put((gpu_id, e))
