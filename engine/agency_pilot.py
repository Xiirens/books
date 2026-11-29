"""Training and evaluation for initiative and external influence."""
import os
os.environ.setdefault('HF_HUB_OFFLINE','1')
import argparse,hashlib,json,gc,random,time
from pathlib import Path
import numpy as np,joblib,torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,precision_score,recall_score,balanced_accuracy_score,confusion_matrix
from feature_lab import Encoder,encode,tokenizer_for

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data/agency_pilot_v1';OUT=ROOT/'results/agency_pilot_v1';IDS=[14,15]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def labels(rows):return np.array([[np.nan if v is None else v for v in r['labels']] for r in rows],dtype=np.float32)
def probabilities(heads,x):return np.stack([h.predict_proba(x)[:,1] for h in heads],axis=1)
def fit_heads(x,y):
    heads=[]
    for j in range(2):
        keep=np.isfinite(y[:,j]);assert len(set(y[keep,j]))==2
        heads.append(LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=42).fit(x[keep],y[keep,j]))
    return heads
def metric(y,s):
    features=[]
    for j,k in enumerate(IDS):
        keep=np.isfinite(y[:,j]);yy=y[keep,j].astype(int);ss=s[keep,j];pred=ss>=.5;eligible=len(set(yy))==2
        features.append(dict(id=k,known=int(keep.sum()),unknown=int((~keep).sum()),positive=int(yy.sum()),negative=int((yy==0).sum()),eligible=eligible,
            f1=float(f1_score(yy,pred,zero_division=0)) if len(yy) else None,
            precision=float(precision_score(yy,pred,zero_division=0)) if len(yy) else None,recall=float(recall_score(yy,pred,zero_division=0)) if len(yy) else None,
            balanced_accuracy=float(balanced_accuracy_score(yy,pred)) if eligible else None,confusion=confusion_matrix(yy,pred,labels=[0,1]).tolist(),
            unknown_extreme_scores=int(np.sum((s[~keep,j]<.1)|(s[~keep,j]>.9)))))
    full=np.isfinite(y).all(1)
    return dict(n=len(y),known_labels=int(np.isfinite(y).sum()),total_labels=int(y.size),coverage=float(np.isfinite(y).mean()),
        macro_f1=float(np.mean([r['f1'] for r in features if r['eligible']])) if any(r['eligible'] for r in features) else None,
        macro_ba=float(np.mean([r['balanced_accuracy'] for r in features if r['eligible']])) if any(r['eligible'] for r in features) else None,
        both_known=int(full.sum()),both_correct=int(np.sum(np.all((s[full]>=.5)==y[full],axis=1))),features=features)

def validate_annotation(r,text):
    assert r['text']==text,(r['id'],'text changed');assert len(r['labels'])==len(r['evidence'])==len(r['reasons'])==2
    for v,e,reason in zip(r['labels'],r['evidence'],r['reasons']):
        assert v is None or type(v) is int and v in [0,1]
        assert isinstance(e,str) and isinstance(reason,str)
        if v==1:assert e and e in text,(r['id'],e)
        if v is None:assert reason.strip()

def make_review_blind():
    rows=read(DATA/'synthetic_author.json');assert len(rows)==352
    counts={s:sum(r['split']==s for r in rows) for s in ['train','validation','test']};assert counts=={'train':240,'validation':48,'test':64},counts
    for r in rows:validate_annotation(r,r['text'])
    assert len({r['id'] for r in rows})==len(rows)
    normalized=[' '.join(r['text'].casefold().split()) for r in rows];assert len(set(normalized))==len(rows),'Duplicate synthetic text'
    scenes={s:{r['scenario_id'] for r in rows if r['split']==s} for s in counts}
    assert not scenes['train']&scenes['validation'] and not scenes['train']&scenes['test'] and not scenes['test']&scenes['validation']
    tok=tokenizer_for('minilm');lengths=[len(x) for x in tok([r['text'] for r in rows],truncation=False,verbose=False)['input_ids']];assert max(lengths)<=128
    save(DATA/'synthetic_review_blind.json',[dict(id=r['id'],text=r['text']) for r in rows if r['split']!='train'])
    save(DATA/'synthetic_structure_check.json',dict(counts=counts,scenario_counts={s:len(v) for s,v in scenes.items()},max_tokens=max(lengths),exact_duplicates=0))
    print('Blind review ready',counts,flush=True)

def assemble():
    if (DATA/'manifest.json').exists():raise RuntimeError('Labels already frozen')
    author=read(DATA/'synthetic_author.json');review={r['id']:r for r in read(DATA/'synthetic_review_b.json')};assert len(review)==112
    records={s:[] for s in ['train','validation','test']};disputes=[]
    for r in author:
        validate_annotation(r,r['text']);labels_r=list(r['labels'])
        if r['split']!='train':
            b=review[r['id']];validate_annotation(b,r['text'])
            for j in range(2):
                if r['labels'][j]!=b['labels'][j]:disputes.append(dict(id=r['id'],feature=IDS[j],author=r['labels'][j],review=b['labels'][j]))
                if r['labels'][j] is None or b['labels'][j] is None or r['labels'][j]!=b['labels'][j]:labels_r[j]=None
        records[r['split']].append(dict(**{k:v for k,v in r.items() if k!='labels'},labels=labels_r))
    natural=read(DATA/'natural_blind.json');ann={k:{r['id']:r for r in read(DATA/f'natural_annotations_{k}.json')} for k in ['b','c']};merged=[];excluded=[]
    for key in ann:assert set(ann[key])=={r['id'] for r in natural}
    for r in natural:
        a,b=ann['b'][r['id']],ann['c'][r['id']]
        for rr in [a,b]:validate_annotation(rr,r['text']);assert type(rr['usable']) is bool
        if not a['usable'] or not b['usable']:excluded.append(dict(id=r['id'],notes=[a['quality_note'],b['quality_note']]));continue
        yy=[]
        for j in range(2):
            if a['labels'][j]!=b['labels'][j]:disputes.append(dict(id=r['id'],feature=IDS[j],annotator_b=a['labels'][j],annotator_c=b['labels'][j]))
            yy.append(a['labels'][j] if a['labels'][j] is not None and a['labels'][j]==b['labels'][j] else None)
        merged.append(dict(**r,labels=yy,annotations=[a,b]))
    records['natural']=merged
    for name,rr in records.items():save(DATA/f'{name}.json',rr)
    save(DATA/'disagreements.json',disputes);save(DATA/'excluded_natural.json',excluded)
    tok=tokenizer_for('minilm')
    for name,rr in records.items():assert max(len(x) for x in tok([r['text'] for r in rr],truncation=False,verbose=False)['input_ids'])<=128,name
    save(DATA/'manifest.json',dict(policy_sha256=sha(DATA/'POLICY.txt'),counts={s:len(v) for s,v in records.items()},
        hashes={s:sha(DATA/f'{s}.json') for s in records},feature_ids=IDS,
        annotation='Synthetic train: single assistant. Synthetic validation/test: author and blinded reviewer. Natural transfer: two blinded assistants, disagreements/unknowns masked. Same model family; no human gold.',
        splits='Synthetic scenario families disjoint. Natural Russian literary fragments only for transfer evaluation; no fine-tuning on their labels.',
        scope='Working operationalization, not supervisor-approved definition; voluntary evidence and non-agentive presentation, not grammatical voice alone.',
        disagreements=len(disputes),excluded_natural=len(excluded)))
    print('Frozen',read(DATA/'manifest.json')['counts'],flush=True)

def masked_bce(logits,y):
    mask=torch.isfinite(y)
    if not mask.any():return logits.sum()*0
    loss=nn_loss(logits,y.nan_to_num());return loss[mask].mean()
def nn_loss(logits,y):return torch.nn.functional.binary_cross_entropy_with_logits(logits,y,reduction='none')

class Predictor:
    def __init__(self,name=None,device=None):
        self.name=name or read(OUT/'selected.json')['deployment'];self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu');self.tok=tokenizer_for('minilm');self.model=None;torch.set_num_threads(4)
        if self.name=='tfidf':self.bundle=joblib.load(OUT/'tfidf.joblib')
        else:
            self.model=Encoder()
            if self.name=='frozen':self.heads=joblib.load(OUT/'frozen.joblib')
            else:
                ck=torch.load(OUT/(self.name+'.pt'),map_location='cpu',weights_only=True);assert ck['features']==IDS;self.model.load_state_dict(ck['state_dict'])
            self.model.to(self.device).eval()
    def predict(self,texts):
        if not texts or any(not t.strip() for t in texts):raise ValueError('Нужны непустые фрагменты')
        if max(len(x) for x in self.tok(texts,truncation=False,verbose=False)['input_ids'])>128:raise ValueError('Фрагмент длиннее128токенов; обрезание отключено')
        if self.name=='tfidf':return probabilities(self.bundle['heads'],self.bundle['vectorizer'].transform(texts))
        z=encode(self.model,self.tok,texts,self.name=='frozen')
        return probabilities(self.heads,z) if self.name=='frozen' else 1/(1+np.exp(-np.clip(z,-40,40)))

def train():
    if (OUT/'selected.json').exists():raise RuntimeError('Selection already frozen')
    manifest=read(DATA/'manifest.json');assert sha(DATA/'POLICY.txt')==manifest['policy_sha256']
    for s,h in manifest['hashes'].items():assert sha(DATA/f'{s}.json')==h
    train=read(DATA/'train.json');val=read(DATA/'validation.json');xt=[r['text'] for r in train];xv=[r['text'] for r in val];yt=labels(train);yv=labels(val);torch.set_num_threads(4);start=time.time()
    save(OUT/'protocol.json',dict(features=IDS,manifest=manifest,seeds=[42,43,44],max_epochs=12,patience=3,encoder_lr=1e-5,head_lr=.0002,batch=16,
        checkpoint='Minimum validation masked BCE per seed',family='Maximum validation macroF1 over labels with both classes; fine-tune mean over3seeds, deployment seed42 fixed',threshold=.5,
        unknown='Masked during training and metrics; no learned abstention head',source='Fresh local pretrained MiniLM encoder, not old39/40weights',test='Read for scoring only after selected.json saved',code_sha256=sha(Path(__file__))))
    vector=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=30000,sublinear_tf=True);heads=fit_heads(vector.fit_transform(xt),yt);joblib.dump(dict(vectorizer=vector,heads=heads),OUT/'tfidf.joblib');validation={'tfidf':metric(yv,probabilities(heads,vector.transform(xv)))}
    torch.manual_seed(42);base=Encoder().cuda();tok=tokenizer_for('minilm');et=encode(base,tok,xt,True);ev=encode(base,tok,xv,True);heads=fit_heads(et,yt);joblib.dump(heads,OUT/'frozen.joblib');validation['frozen']=metric(yv,probabilities(heads,ev));del base;gc.collect();torch.cuda.empty_cache()
    tokens=tok(xt,padding=True,truncation=False,return_tensors='pt');assert tokens['input_ids'].shape[1]<=128;y=torch.tensor(yt,device='cuda');history={}
    for seed in [42,43,44]:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);model=Encoder().cuda();optimizer=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':1e-5},{'params':model.head.parameters(),'lr':.0002}],weight_decay=.01);best=float('inf');stale=0;hh=[];name=f'finetune_s{seed}'
        for epoch in range(1,13):
            model.train();losses=[]
            for ix in torch.randperm(len(train)).split(16):
                optimizer.zero_grad(set_to_none=True);loss=masked_bce(model({k:v[ix].cuda() for k,v in tokens.items()}),y[ix])
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();losses.append(float(loss.detach()))
            logits=encode(model,tok,xv);vl=float(masked_bce(torch.tensor(logits),torch.tensor(yv)));hh.append(dict(epoch=epoch,train_bce=float(np.mean(losses)),validation_bce=vl));print(name,hh[-1],flush=True)
            if vl<best-1e-5:best=vl;stale=0;torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},features=IDS,epoch=epoch),OUT/(name+'.pt'))
            else:stale+=1
            if stale>=3:break
        model.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True,map_location='cpu')['state_dict']);validation[name]=metric(yv,1/(1+np.exp(-np.clip(encode(model,tok,xv),-40,40))));history[name]=hh;del model,optimizer;gc.collect();torch.cuda.empty_cache()
    scores={k:validation[k]['macro_f1'] for k in ['tfidf','frozen']};scores['finetune']=float(np.mean([validation[f'finetune_s{s}']['macro_f1'] for s in [42,43,44]]));family=max(scores,key=scores.get);deployment='finetune_s42' if family=='finetune' else family
    save(OUT/'selected.json',dict(family=family,deployment=deployment,validation_scores=scores,threshold=.5));save(OUT/'validation.json',validation);save(OUT/'history.json',history);save(OUT/'training_time.json',dict(seconds=time.time()-start,device=torch.cuda.get_device_name(0)));print('SELECTED',deployment,flush=True)

def evaluate():
    if (OUT/'evaluation.json').exists():raise RuntimeError('Already evaluated')
    selected=read(OUT/'selected.json');results={};predictions={}
    for split in ['test','natural']:
        rows=read(DATA/f'{split}.json');y=labels(rows);xx=[r['text'] for r in rows];results[split]={};predictions[split]={}
        for name in ['tfidf','frozen','finetune_s42','finetune_s43','finetune_s44']:
            pred=Predictor(name);scores=pred.predict(xx);results[split][name]=metric(y,scores);predictions[split][name]=[dict(id=r['id'],scores=s.tolist()) for r,s in zip(rows,scores)];del pred;gc.collect();torch.cuda.empty_cache();print(split,name,results[split][name]['macro_f1'],'coverage',results[split][name]['coverage'],flush=True)
    save(OUT/'evaluation.json',dict(selected=selected,results=results));save(OUT/'predictions.json',predictions)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True);p=argparse.ArgumentParser();p.add_argument('stage',choices=['make_review_blind','assemble','train','evaluate']);a=p.parse_args();globals()[a.stage]()
