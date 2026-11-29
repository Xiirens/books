"""Multi-label text encoder and inference."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from narrative_schema import CORE_IDS
from style_common import ROOT

def tokenizer_for(family):
    # transformers 4.57's local-path Mistral heuristic misidentifies old BERT configs.
    return AutoTokenizer.from_pretrained(ROOT/f'models/{family}',local_files_only=True,fix_mistral_regex=False)

class NarrativeModel(nn.Module):
    def __init__(self,family):
        super().__init__()
        self.family=family
        self.encoder=AutoModel.from_pretrained(ROOT/f'models/{family}',local_files_only=True)
        self.head=nn.Linear(self.encoder.config.hidden_size,len(CORE_IDS))
    def forward(self,inputs,return_embedding=False):
        h=self.encoder(**inputs).last_hidden_state
        mask=inputs['attention_mask'].unsqueeze(-1).to(h.dtype)
        pooled=(h*mask).sum(1)/mask.sum(1).clamp(min=1)
        return pooled if return_embedding else self.head(pooled)

def encode_batches(model,tokens,device='cuda',batch_size=32,embedding=False):
    model.eval(); pieces=[]
    with torch.inference_mode():
        for start in range(0,len(tokens['input_ids']),batch_size):
            batch={k:v[start:start+batch_size].to(device) for k,v in tokens.items()}
            with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                p=model(batch,return_embedding=embedding)
            pieces.append(p.float().cpu().numpy())
    return np.concatenate(pieces)

def load_model(name,device='cuda'):
    checkpoint=torch.load(ROOT/f'models/{name}.pt',map_location='cpu',weights_only=True)
    model=NarrativeModel(checkpoint['family'])
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval(),tokenizer_for(checkpoint['family'])
