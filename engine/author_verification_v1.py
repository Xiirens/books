"""Authorship verification across works with disjoint authors."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score, roc_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/author_verification_v1'
OUT=ROOT/'results/author_verification_v1'
SPLITS=['train','validation','test']
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def records(): return read(DATA/'records.json')
def tokenizer(): return AutoTokenizer.from_pretrained(ROOT/'models/minilm',local_files_only=True)

def prepare():
    if (DATA/'protocol.json').exists(): raise RuntimeError('Prepared already; preserve frozen protocol.')
    rows=[json.loads(l) for l in (ROOT/'data/narrative/author_excerpts.jsonl').read_text(encoding='utf-8').splitlines()]
    ids=[r['sample_id'] for r in rows]; assert len(set(ids))==len(ids)
    normalized=[' '.join(r['text'].casefold().split()) for r in rows]
    assert len(set(normalized))==len(rows)
    authors={s:{r['author'] for r in rows if r['split']==s} for s in SPLITS}
    assert all(not authors[a]&authors[b] for i,a in enumerate(SPLITS) for b in SPLITS[i+1:])
    rng=random.Random(18221); pair_counts={}; allpairs={}
    for split,n in zip(SPLITS,[10000,1600,1600]):
        by={a:[i for i,r in enumerate(rows) if r['author']==a] for a in sorted(authors[split])}
        pairs=[];seen=set();counts={0:0,1:0}
        while len(pairs)<n:
            y=0 if counts[0]<n//2 else 1
            if counts[1]<n//2 and counts[0]>=counts[1]: y=1
            a=rng.choice(sorted(by));i=rng.choice(by[a]);ra=rows[i]
            if y: options=[j for j in by[a] if rows[j]['work_group']!=ra['work_group']]
            else:
                others=[b for b in by if b!=a and rows[by[b][0]]['period']==ra['period']]
                if not others: others=[b for b in by if b!=a]
                options=by[rng.choice(others)]
            j=rng.choice(options); key=tuple(sorted((i,j)))
            if key in seen: continue
            seen.add(key);counts[y]+=1;pairs.append(dict(a=i,b=j,label=y))
        rng.shuffle(pairs);allpairs[split]=pairs;pair_counts[split]=counts
        save(DATA/f'{split}_pairs.json',pairs)
    save(DATA/'records.json',rows)
    save(DATA/'protocol.json',dict(seed=42,pair_seed=18221,counts=pair_counts,
        authors={s:sorted(v) for s,v in authors.items()},source_sha256=digest(ROOT/'data/narrative/author_excerpts.jsonl'),
        encoder='Fresh pretrained multilingual MiniLM; shared bi-encoder; full document token windows, weighted mean then L2 norm',
        loss='BCEWithLogits(positive learned scale * cosine + learned bias); encoder and scalar parameters optimized jointly',
        max_tokens=128,train_pairs=10000,epochs=3,batch_pairs=8,encoder_lr=1e-5,score_lr=1e-3,
        checkpoint='Maximum validation cosine ROC-AUC; fixed three epochs, one seed; no test evaluation before selection',
        classifiers='Fixed C=1 standardized logistic regression fitted on training pairs; threshold chosen by validation balanced accuracy',
        methods=['tfidf','frozen','finetuned','profile_only','finetuned_profile'],
        profile='Frozen hybrid8, token-weighted window mean; used as descriptive density, not document presence probability',
        selection='Maximum validation ROC-AUC, ties follow declared method order; old demos remain unchanged',
        limitations=['Existing test authors have appeared in earlier experiments: not a new external holdout.',
            'Literary Russian only. Pairs dependent and approximately balanced. Scores not universal author probabilities.',
            'Profile extractor already developed on validation/test authors, although profile neural training authors remain disjoint; combination exploratory.',
            'Pretrained model may have encountered these public books. No claim of genre invariance.'],
        data_sha256={s:digest(DATA/f'{s}_pairs.json') for s in SPLITS},records_sha256=digest(DATA/'records.json')))
    print('Prepared',len(rows),'texts',pair_counts,flush=True)

def token_windows(tok, texts):
    result=[]
    for text in texts:
        ids=tok(text,add_special_tokens=False,verbose=False)['input_ids']
        if not ids: raise ValueError('Empty text')
        # Local fast tokenizer has a backend postprocessor but its Python
        # build_inputs_with_special_tokens is a no-op. Match actual encoding.
        assert tok('тест')['input_ids']==[tok.cls_token_id]+tok('тест',add_special_tokens=False)['input_ids']+[tok.sep_token_id]
        windows=[[tok.cls_token_id]+ids[i:i+126]+[tok.sep_token_id] for i in range(0,len(ids),126)]
        assert sum(len(w)-2 for w in windows)==len(ids)
        result.append(windows)
    return result

class Encoder(nn.Module):
    def __init__(self):
        super().__init__();self.base=AutoModel.from_pretrained(ROOT/'models/minilm',local_files_only=True)
        self.log_scale=nn.Parameter(torch.tensor(np.log(10.),dtype=torch.float32));self.bias=nn.Parameter(torch.tensor(-5.))
    def documents(self,docs,device):
        flat=[w for d in docs for w in d]; owners=[i for i,d in enumerate(docs) for w in d]
        n=max(map(len,flat));ids=torch.full((len(flat),n),self.base.config.pad_token_id,dtype=torch.long,device=device);mask=torch.zeros_like(ids)
        for i,w in enumerate(flat):ids[i,:len(w)]=torch.tensor(w,device=device);mask[i,:len(w)]=1
        hidden=self.base(input_ids=ids,attention_mask=mask).last_hidden_state
        z=(hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        weights=torch.tensor([len(w)-2 for w in flat],device=device,dtype=z.dtype)
        owner=torch.tensor(owners,device=device)
        pooled=z.new_zeros((len(docs),z.shape[1])).index_add(0,owner,z*weights[:,None])
        total=z.new_zeros(len(docs)).index_add(0,owner,weights)
        return nn.functional.normalize(pooled/total[:,None],dim=1)

def embeddings(model,windows,device='cuda',batch=8):
    model.eval();out=[]
    with torch.inference_mode():
        for i in range(0,len(windows),batch):out.append(model.documents(windows[i:i+batch],device).cpu().numpy())
    return np.concatenate(out)
def cosine(z,pairs):
    return np.array([np.dot(z[r['a']],z[r['b']]) for r in pairs])
def validate_data():
    p=read(DATA/'protocol.json');assert digest(DATA/'records.json')==p['records_sha256']
    rows=records()
    for s in SPLITS:
        assert digest(DATA/f'{s}_pairs.json')==p['data_sha256'][s]
        for r in read(DATA/f'{s}_pairs.json'):
            a,b=rows[r['a']],rows[r['b']]
            assert a['split']==b['split']==s and a['work_group']!=b['work_group']
            assert r['label']==int(a['author']==b['author'])

def train():
    if (OUT/'training_complete.json').exists():raise RuntimeError('Training already completed')
    validate_data();torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for this training run')
    rows=records();tok=tokenizer();windows=token_windows(tok,[r['text'] for r in rows])
    # Only training and validation contribute to optimization/checkpoint choice.
    tr=read(DATA/'train_pairs.json');va=read(DATA/'validation_pairs.json');y=np.array([p['label'] for p in va])
    vi=[i for i,r in enumerate(rows) if r['split']=='validation'];remap={j:i for i,j in enumerate(vi)}
    vp=[dict(a=remap[p['a']],b=remap[p['b']]) for p in va]
    model=Encoder().cuda();opt=torch.optim.AdamW([{'params':model.base.parameters(),'lr':1e-5},
        {'params':[model.log_scale,model.bias],'lr':1e-3}],weight_decay=.01)
    best=-1;history=[];start=time.time();rng=np.random.default_rng(42)
    initial=roc_auc_score(y,cosine(embeddings(model,[windows[i] for i in vi]),vp))
    save(OUT/'initial_validation.json',dict(cosine_auc=float(initial)))
    print('Initial validation cosine AUC',initial,flush=True)
    for epoch in range(1,4):
        model.train();order=rng.permutation(len(tr));losses=[]
        for step,beg in enumerate(range(0,len(tr),8)):
            batch=[tr[i] for i in order[beg:beg+8]]
            docs=[windows[p['a']] for p in batch]+[windows[p['b']] for p in batch]
            z=model.documents(docs,'cuda');n=len(batch);sim=(z[:n]*z[n:]).sum(1)
            logits=model.log_scale.exp().clamp(max=100)*sim+model.bias
            target=torch.tensor([p['label'] for p in batch],device='cuda',dtype=torch.float32)
            loss=nn.functional.binary_cross_entropy_with_logits(logits,target)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            losses.append(float(loss.detach()))
            if (step+1)%100==0:print('epoch',epoch,'step',step+1,'loss',round(float(np.mean(losses[-100:])),4),'seconds',round(time.time()-start),flush=True)
        score=float(roc_auc_score(y,cosine(embeddings(model,[windows[i] for i in vi]),vp)))
        row=dict(epoch=epoch,loss=float(np.mean(losses)),validation_cosine_auc=score,seconds=time.time()-start)
        history.append(row);save(OUT/'history.json',history);print(row,flush=True)
        if score>best:
            best=score;torch.save(model.state_dict(),OUT/'encoder.pt');save(OUT/'checkpoint.json',row)
    save(OUT/'training_complete.json',dict(best_validation_auc=best,elapsed=time.time()-start,device=torch.cuda.get_device_name(0),
        code_sha256=digest(Path(__file__)),checkpoint_sha256=digest(OUT/'encoder.pt')))

def pair_x(kind,pairs,z,profile,tfidf):
    a=np.array([p['a'] for p in pairs]);b=np.array([p['b'] for p in pairs])
    if kind=='tfidf':return np.asarray(tfidf[a].multiply(tfidf[b]).sum(1)).reshape(-1,1)
    if kind=='profile_only':return np.c_[np.abs(profile[a]-profile[b]),profile[a]*profile[b]]
    e=z['frozen' if kind=='frozen' else 'finetuned'];c=np.sum(e[a]*e[b],axis=1)[:,None]
    if kind=='finetuned_profile':return np.c_[c,np.abs(profile[a]-profile[b]),profile[a]*profile[b]]
    return c

def threshold(y,s):
    fp,tp,t=roc_curve(y,s);finite=np.isfinite(t);idx=np.flatnonzero(finite)[np.argmax((tp-fp)[finite])];return float(t[idx])
def metrics(y,s,t):return dict(roc_auc=float(roc_auc_score(y,s)),balanced_accuracy=float(balanced_accuracy_score(y,s>=t)),f1=float(f1_score(y,s>=t)),threshold=t,n=len(y))

def extract():
    """Cache text features; test labels are used only by integrity checks, not fitting or metrics."""
    validate_data();torch.set_num_threads(4);rows=records();windows=token_windows(tokenizer(),[r['text'] for r in rows])
    import gc
    for kind in ['frozen','finetuned']:
        path=OUT/f'{kind}_embeddings.npy'
        if path.exists():continue
        model=Encoder()
        if kind=='finetuned':model.load_state_dict(torch.load(OUT/'encoder.pt',weights_only=True,map_location='cpu'))
        model.cuda();np.save(path,embeddings(model,windows));del model;gc.collect();torch.cuda.empty_cache();print('Extracted',kind,flush=True)
    if not (OUT/'profiles.npy').exists():
        from profile_hybrid import Hybrid
        hybrid=Hybrid('cuda');chunks=[];weights=[];owners=[]
        for i,r in enumerate(rows):
            split=hybrid.chunker.predict_document(r['text'])
            for c in split['chunks']:chunks.append(c['text']);weights.append(c['tokens']);owners.append(i)
        scores=hybrid.predict(chunks);profile=np.zeros((len(rows),8));total=np.zeros(len(rows))
        for i,w,s in zip(owners,weights,scores):profile[i]+=w*s;total[i]+=w
        profile/=total[:,None];np.save(OUT/'profiles.npy',profile)
        save(OUT/'profile_extraction.json',dict(texts=len(rows),windows=len(chunks),feature_ids=list(hybrid.routes),
            selection_sha256=digest(ROOT/'results/profile_hybrid_v1/selected.json')))
        print('Extracted hybrid profiles',len(chunks),'windows',flush=True)

def select():
    if (OUT/'selection.json').exists():raise RuntimeError('Selection already frozen')
    rows=records();p=read(DATA/'protocol.json');extract()
    vector=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=40000,sublinear_tf=True)
    vector.fit([r['text'] for r in rows if r['split']=='train']);tf=vector.transform([r['text'] for r in rows]);joblib.dump(vector,OUT/'vectorizer.joblib')
    z={k:np.load(OUT/f'{k}_embeddings.npy') for k in ['frozen','finetuned']};profile=np.load(OUT/'profiles.npy')
    pairs={s:read(DATA/f'{s}_pairs.json') for s in ['train','validation']};y={s:np.array([r['label'] for r in v]) for s,v in pairs.items()}
    summary={};training_metrics={};best=None
    for kind in p['methods']:
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=42))
        clf.fit(pair_x(kind,pairs['train'],z,profile,tf),y['train'])
        score=clf.predict_proba(pair_x(kind,pairs['validation'],z,profile,tf))[:,1];t=threshold(y['validation'],score)
        summary[kind]=metrics(y['validation'],score,t);joblib.dump(dict(classifier=clf,threshold=t,kind=kind),OUT/f'{kind}.joblib')
        training_metrics[kind]=metrics(y['train'],clf.predict_proba(pair_x(kind,pairs['train'],z,profile,tf))[:,1],t)
        if best is None or summary[kind]['roc_auc']>summary[best]['roc_auc']:best=kind
        print('Validation',kind,summary[kind],flush=True)
    save(OUT/'selection.json',dict(selected=best,validation=summary,training=training_metrics,checkpoint_sha256=digest(OUT/'encoder.pt'),
        bundle_sha256={k:digest(OUT/f'{k}.joblib') for k in p['methods']}))

def evaluate():
    if (OUT/'test.json').exists():raise RuntimeError('Final test already evaluated')
    validate_data();sel=read(OUT/'selection.json');assert digest(OUT/'encoder.pt')==sel['checkpoint_sha256']
    rows=records();pairs=read(DATA/'test_pairs.json');y=np.array([r['label'] for r in pairs])
    z={k:np.load(OUT/f'{k}_embeddings.npy') for k in ['frozen','finetuned']};profile=np.load(OUT/'profiles.npy')
    tf=joblib.load(OUT/'vectorizer.joblib').transform([r['text'] for r in rows]);summary={};pred={};sensitivity={}
    for kind in read(DATA/'protocol.json')['methods']:
        assert digest(OUT/f'{kind}.joblib')==sel['bundle_sha256'][kind]
        bundle=joblib.load(OUT/f'{kind}.joblib');s=bundle['classifier'].predict_proba(pair_x(kind,pairs,z,profile,tf))[:,1]
        summary[kind]=metrics(y,s,bundle['threshold']);pred[kind]=s.tolist();sensitivity[kind]=[]
        for author in sorted({r['author'] for r in rows if r['split']=='test'}):
            keep=np.array([author not in [rows[r['a']]['author'],rows[r['b']]['author']] for r in pairs])
            sensitivity[kind].append(dict(omitted_author=author,**metrics(y[keep],s[keep],bundle['threshold'])))
        print('TEST',kind,summary[kind],flush=True)
    save(OUT/'test.json',dict(selected=sel['selected'],metrics=summary,leave_one_author_out=sensitivity,
        note='Sensitivity ranges are not confidence intervals. Existing test corpus, no external validation.'))
    save(OUT/'test_predictions.json',dict(pairs=pairs,scores=pred))

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','train','extract','select','evaluate']);args=parser.parse_args()
    globals()[args.stage]()
