"""Symmetric features for authorship verification."""
import re
import numpy as np
import torch
from razdel import sentenize
from sklearn.preprocessing import normalize
from narrative_model import encode_batches

FUNCTION_WORDS='и а но или что чтобы как когда если пока хотя потому поэтому же ли бы ведь вот даже только уже ещё еще не ни да нет в на с со к ко у о об от до из за по под над при для без через я мы ты вы он она оно они мой твой наш ваш свой его её их'.split()
STAT_NAMES=['word_length','sentence_words','type_token_ratio','uppercase','comma','semicolon','colon','dash','question','exclamation','quotes']+[f'word:{w}' for w in FUNCTION_WORDS]

def text_statistics(text):
    words=re.findall(r'[А-Яа-яЁё]+',text);lower=[w.lower() for w in words];n=max(1,len(words))
    sent=max(1,len(list(sentenize(text))))
    return np.array([np.mean([len(w) for w in words]) if words else 0,n/sent,len(set(lower))/n,
        sum(w[0].isupper() for w in words)/n]+[sum(text.count(c) for c in symbols)/n for symbols in [',',';',':','—–-','?','!','«»“”"']]+[lower.count(w)/n for w in FUNCTION_WORDS],dtype=np.float32)

def neural_text_features(model,tokenizer,texts,batch_size=32):
    """Non-overlapping 128-token windows, token-count weighted mean over ALL windows.

    Profile is average window score, not probability of presence anywhere in a document.
    """
    tokens=tokenizer(texts,truncation=True,max_length=128,padding='max_length',return_overflowing_tokens=True,return_tensors='pt')
    owners=tokens.pop('overflow_to_sample_mapping').numpy()
    weights=(tokens['attention_mask'].sum(1)-2).clamp(min=1).numpy()
    device=next(model.parameters()).device.type
    embeddings=encode_batches(model,tokens,device,batch_size,embedding=True)
    head_w=model.head.weight.detach().float().cpu().numpy();head_b=model.head.bias.detach().float().cpu().numpy()
    probabilities=1/(1+np.exp(-np.clip(embeddings@head_w.T+head_b,-40,40)))
    pooled=[];profile=[];counts=[]
    for i in range(len(texts)):
        ix=owners==i;pooled.append(np.average(embeddings[ix],axis=0,weights=weights[ix]));profile.append(np.average(probabilities[ix],axis=0,weights=weights[ix]));counts.append(int(ix.sum()))
    return normalize(np.array(pooled)),np.array(profile),counts

def pair_features(a,b,features,variant):
    a=np.asarray(a);b=np.asarray(b);p=features['profile'];e=features['embedding'];s=features['statistics'];x=features['tfidf']
    chunks=[];names=[]
    if variant in ['profile','combined']:
        chunks.extend([np.abs(p[a]-p[b]),p[a]*p[b]])
        names.extend([f'profile_abs_{i}' for i in range(p.shape[1])]+[f'profile_product_{i}' for i in range(p.shape[1])])
    if variant in ['embedding','combined']:
        chunks.extend([np.abs(e[a]-e[b]),e[a]*e[b]])
        names.extend([f'emb_abs_{i}' for i in range(e.shape[1])]+[f'emb_product_{i}' for i in range(e.shape[1])])
    if variant in ['surface','combined']:
        cosine=np.asarray(x[a].multiply(x[b]).sum(axis=1)).ravel()[:,None]
        chunks.extend([cosine,np.abs(s[a]-s[b])])
        names.extend(['character_cosine']+[f'stat_abs_{v}' for v in STAT_NAMES])
    return np.concatenate(chunks,axis=1),names
