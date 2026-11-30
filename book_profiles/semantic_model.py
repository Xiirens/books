"""Shared encoder and independent local-feature heads for training and inference."""

import numpy as np
import torch
from torch import nn
from transformers import AutoModel
from .feature_schema import FEATURE_IDS


class Student(nn.Module):

    def __init__(self, model_dir, finetune, pooling="all"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(self.encoder.config.hidden_size, len(FEATURE_IDS))
        self.finetune = finetune
        assert pooling in ["all", "target"]
        self.pooling = pooling
        if not finetune:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, batch):
        if not self.finetune:
            self.encoder.eval()
        hidden = self.encoder(
            **{k: v for k, v in batch.items() if k != "target_mask"}
        ).last_hidden_state
        mask = batch["target_mask" if self.pooling == "target" else "attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(self.dropout(pooled))


def collate_inputs(encoded, tokenizer, device, include_target=True):
    tokens = [{k: v for k, v in row.items() if k in tokenizer.model_input_names} for row in encoded]
    batch = tokenizer.pad(tokens, padding=True, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items() if k in tokenizer.model_input_names}
    if include_target:
        length = batch["input_ids"].shape[1]
        masks = [row["target_mask"] + [0] * (length - len(row["target_mask"])) for row in encoded]
        batch["target_mask"] = torch.tensor(masks, device=device)
    return batch


def predict(model, encoded, tokenizer, device, batch_size=16):
    model.eval()
    out = []
    for start in range(0, len(encoded), batch_size):
        x = collate_inputs(encoded[start : start + batch_size], tokenizer, device)
        with (
            torch.inference_mode(),
            torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"),
        ):
            score = torch.sigmoid(model(x)).float().cpu().numpy()
        out.extend(score)
    return np.asarray(out, dtype=np.float32).reshape(-1, len(FEATURE_IDS))
