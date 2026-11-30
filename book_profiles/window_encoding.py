import numpy as np
import torch


def prepare_single_sequence(ids, tokenizer):
    assert tokenizer.cls_token_id is not None and tokenizer.sep_token_id is not None
    full = [tokenizer.cls_token_id] + list(ids) + [tokenizer.sep_token_id]
    x = {"input_ids": full, "attention_mask": [1] * len(full)}
    if "token_type_ids" in tokenizer.model_input_names:
        x["token_type_ids"] = [0] * len(full)
    return x


def encode_windows(windows, tokenizer, model, max_len, device):
    means = []
    stats = []
    allowance = max_len - tokenizer.num_special_tokens_to_add(pair=False)
    for window in windows:
        ids = tokenizer.encode(window, add_special_tokens=False, truncation=False)
        vectors = []
        weights = []
        for start in range(0, len(ids), allowance):
            chunk = ids[start : start + allowance]
            x = prepare_single_sequence(chunk, tokenizer)
            assert len(x["input_ids"]) <= max_len
            batch = {
                k: torch.tensor([v], device=device)
                for k, v in x.items()
                if k in tokenizer.model_input_names
            }
            with torch.inference_mode():
                hidden = model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
            vectors.append(pooled[0].cpu().numpy())
            weights.append(len(chunk))
        assert sum(weights) == len(ids)
        means.append(np.average(np.asarray(vectors), axis=0, weights=weights))
        stats.append(
            dict(tokens=len(ids), chunks=len(weights), tokens_processed=sum(weights), truncated=0)
        )
    vector = np.mean(means, axis=0)
    vector = vector / max(np.linalg.norm(vector), 1e-12)
    return (vector.astype(np.float32), stats)
