"""Fixed-padding adapter of the candidate's original manual inference helper.

Reuses original mean pooling and the same Transformer path. Global padding is
frozen before sharding, so worker-count comparisons do not change padded work.
"""
import torch
import torch.nn.functional as F
from course.original_gpu_helpers.gpu_encode_refactor import _mean_pool

def encode_controlled(texts,model,precision,batch_size,padding_length,device):
    transformer=model[0].auto_model
    dtype={"fp32":torch.float32,"fp16":torch.float16,"bf16":torch.bfloat16}[precision]
    transformer.to(device=device,dtype=dtype).eval()
    encoded=model[0].tokenizer(texts,padding="max_length",truncation=True,max_length=padding_length,return_tensors="pt")
    ids,mask=encoded["input_ids"],encoded["attention_mask"]
    if ids.shape[1]!=padding_length:raise ValueError("Global padding length not applied")
    work={"shape":list(ids.shape),"padded_token_slots":ids.numel(),"nonpadding_tokens":int(mask.sum())}
    chunks=[]
    with torch.inference_mode():
        for start in range(0,len(texts),batch_size):
            batch_ids=ids[start:start+batch_size].to(device)
            batch_mask=mask[start:start+batch_size].to(device)
            output=transformer(input_ids=batch_ids,attention_mask=batch_mask)
            chunks.append(_mean_pool(output.last_hidden_state.float(),batch_mask.float()))
    return F.normalize(torch.cat(chunks),p=2,dim=1),work
