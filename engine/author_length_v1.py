"""Length-controlled authorship evaluation."""
import argparse,csv,hashlib,itertools,random,re
from collections import defaultdict
import numpy as np,joblib
from razdel import sentenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,f1_score,brier_score_loss,confusion_matrix
from author_verification_v1 import ROOT,OUT as OLD_OUT,read,save,digest

DATA=ROOT/'data/author_length_v1';OUT=ROOT/'results/author_length_v1'
TARGETS=[100,250,500];CONDITIONS=list(itertools.combinations_with_replacement(TARGETS,2))
METHODS=['legacy','pooled','length_aware'];WORD=re.compile('[А-Яа-яЁё]+')

def freeze():
    if (DATA/'protocol.json').exists():raise RuntimeError('Protocol frozen already')
    save(DATA/'protocol.json',dict(target_words=TARGETS,conditions=CONDITIONS,seed=18224,
        sample='Nonoverlapping500word sentence-complete anchors, max650words, middle80percent of source sentences; up to8anchors per RSD work,4per external work; nested100/250/500prefixes.',
        partitions='Same old author assignments; external Blok/Bryusov/Herzen all held out from fitting, but already inspected in prior experiments.',
        base_pair_caps_per_class={'train':1500,'validation':600,'test':600,'external':400},
        pair_policy='Positive pairs cross-work. Balanced labels in every length condition. RSD negatives period-matched where available; external unrestricted. Base pairs and their six length variants dependent.',
        methods=METHODS,legacy='Previously selected TFIDF and classifier and threshold; unchanged.',
        vectorizer='char3-5,max40000,min_df3,sublinear; fit only the longest training variant once per anchor',
        classifier='StandardScaler + LogisticRegression(C=1,max_iter=3000,seed42). Fit on mixed-length training pairs. Fixed probability-score threshold0.5; no threshold tuning.',
        length_features=['cosine','log_geometric_mean_words','absolute_log_word_ratio','cosine_times_log_mean','cosine_times_log_ratio','inverse_sqrt_word_product'],
        selection='Maximum validation macro balanced accuracy across six length conditions. Prefer legacy then pooled then length_aware on exact ties. Enable expanded-length demo only if selected nonlegacy beats legacy by>=0.02 macroBA and worst-conditionBA does not decrease.',
        inference='Only Russian literary excerpts within100..600words each; score is corpus-specific, not universal probability.',
        training_cv='Fixed five folds of training authors, diagnostic only, no hyperparameter selection; validation/test/external not used.',
        evaluation='Freeze selection and hashes before computing reused-test/external metrics; preserve predictions; no retuning after evaluation.',
        limitations=['No new independent test authors in this stage.','Pairs and nested variants are dependent.','Different source, authors, period and edition effects confounded.','Pretraining exposure unknown.'],
        source_code_sha256=digest(ROOT/'author_length_v1.py')))

def source_sentences(raw):
    lines=[s.strip() for s in raw.splitlines() if s.strip() and not re.search(r'https?://|электронн\w+ библиотек|все права защищены',s,re.I)]
    return [s.text for s in sentenize(' '.join(lines))]

def anchors_from_text(raw,limit):
    sentences=source_sentences(raw);lo=int(.1*len(sentences));hi=int(np.ceil(.9*len(sentences)));sentences=sentences[lo:hi]
    chunks=[];parts=[];n=0;dropped=0
    for sentence in sentences:
        parts.append(sentence);n+=len(WORD.findall(sentence))
        if n>=500:
            if n<=650:chunks.append(parts)
            else:dropped+=1
            parts=[];n=0
    indices=np.linspace(0,len(chunks)-1,min(limit,len(chunks)),dtype=int) if chunks else []
    anchors=[]
    for i in indices:
        prefixes={};parts=[];n=0
        for sentence in chunks[i]:
            parts.append(sentence);n+=len(WORD.findall(sentence))
            for t in TARGETS:
                if t not in prefixes and n>=t:prefixes[t]=' '.join(parts)
        assert len(prefixes)==3
        anchors.append(dict(position=int(i),variants=prefixes))
    return anchors,dict(source_sentences=len(sentences),candidate_anchors=len(chunks),oversized_anchors_dropped=dropped,kept=len(anchors))

def balanced_take(groups,cap,rng):
    groups={k:list(v) for k,v in groups.items()}
    for v in groups.values():rng.shuffle(v)
    result=[]
    while len(result)<cap:
        keys=[k for k,v in groups.items() if v]
        if not keys:break
        rng.shuffle(keys)
        for k in keys:
            if len(result)>=cap:break
            result.append(groups[k].pop())
    return result

def prepare():
    if (DATA/'manifest.json').exists():raise RuntimeError('Data already prepared')
    protocol=read(DATA/'protocol.json');allanchors=[];audit=[];source_hashes={}
    with (ROOT/'data/narrative/documents.csv').open(encoding='utf-8',newline='') as f:docs=list(csv.DictReader(f))
    for doc in docs:
        path=ROOT/'data/rsd'/doc['relative_path'];assert digest(path)==doc['sha256']
        anchors,info=anchors_from_text(path.read_text(encoding='utf-8-sig'),8);source_hashes[str(path.relative_to(ROOT))]=digest(path)
        for a in anchors:allanchors.append(dict(**a,author=doc['author'],work_group=doc['work_group'],title=doc['title'],split=doc['split'],period=doc['period']))
        audit.append(dict(work=doc['work_group'],split=doc['split'],**info))
    external=read(ROOT/'data/author_regularized_v1/external_download_manifest.json');names={'Blok':'А. А. Блок','Bryusov':'В. Я. Брюсов','Herzen':'А. И. Герцен'}
    for doc in external['files']:
        path=ROOT/'data/author_regularized_v1/external_raw'/(hashlib.sha256(doc['path'].encode()).hexdigest()[:16]+'.txt')
        raw=path.read_bytes();assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==doc['sha']
        anchors,info=anchors_from_text(raw.decode('utf-8-sig'),4);source_hashes[str(path.relative_to(ROOT))]=digest(path)
        for a in anchors:allanchors.append(dict(**a,author=names[doc['path'].split('/')[1]],work_group=doc['path'],title=doc['path'].split('/')[-1][:-4],split='external',period='external'))
        audit.append(dict(work=doc['path'],split='external',**info))
    rows=[];anchors=[];seen=set()
    for a in allanchors:
        longtext=a['variants'][500];h=hashlib.sha256(' '.join(longtext.casefold().split()).encode()).hexdigest()
        if h in seen:raise RuntimeError('Duplicate anchor detected')
        seen.add(h);indices={};aid=len(anchors)
        for t in TARGETS:
            text=a['variants'][t];indices[str(t)]=len(rows)
            rows.append(dict(anchor=aid,target=t,text=text,words=len(WORD.findall(text)),**{k:a[k] for k in ['author','work_group','title','split','period']}))
        anchors.append(dict(id=aid,indices=indices,position=a['position'],**{k:a[k] for k in ['author','work_group','split','period']}))
    rng=random.Random(18224);summary={}
    for split in ['train','validation','test','external']:
        aa=[a for a in anchors if a['split']==split];pos=defaultdict(list);neg=defaultdict(list)
        for a,b in itertools.combinations(aa,2):
            if a['work_group']==b['work_group']:continue
            item=dict(a=a['id'],b=b['id'],label=int(a['author']==b['author']))
            if item['label']:pos[a['author']].append(item)
            elif split=='external' or a['period']==b['period']:neg[tuple(sorted([a['author'],b['author']]))].append(item)
        cap=min(protocol['base_pair_caps_per_class'][split],sum(map(len,pos.values())),sum(map(len,neg.values())))
        if cap<10:raise RuntimeError('Too few cross-work pairs '+split)
        bases=balanced_take(pos,cap,rng)+balanced_take(neg,cap,rng);rng.shuffle(bases);pairs=[]
        for k,p in enumerate(bases):
            a,b=anchors[p['a']],anchors[p['b']]
            for ta,tb in CONDITIONS:
                u,v=(ta,tb) if rng.random()<.5 else (tb,ta)
                pairs.append(dict(a=a['indices'][str(u)],b=b['indices'][str(v)],label=p['label'],base=k,condition=f'{ta}/{tb}'))
        save(DATA/f'{split}_pairs.json',pairs);save(DATA/f'{split}_base_pairs.json',bases)
        summary[split]=dict(authors=len({a['author'] for a in aa}),works=len({a['work_group'] for a in aa}),anchors=len(aa),variants=3*len(aa),base_pairs=len(bases),pair_variants=len(pairs))
    save(DATA/'records.json',rows);save(DATA/'anchors.json',anchors);save(DATA/'preparation_audit.json',audit)
    save(DATA/'manifest.json',dict(summary=summary,source_hashes=source_hashes,records_sha256=digest(DATA/'records.json'),pairs_sha256={s:digest(DATA/f'{s}_pairs.json') for s in summary}))
    print(summary,flush=True)

def feature(cosine,wa,wb,kind):
    c=np.asarray(cosine).reshape(-1)
    if kind=='pooled':return c[:,None]
    a=np.asarray(wa,dtype=float);b=np.asarray(wb,dtype=float)
    lm=(np.log(a)+np.log(b))/2;ratio=np.abs(np.log(a)-np.log(b));inv=1/np.sqrt(a*b)
    return np.c_[c,lm,ratio,c*lm,c*ratio,inv]

def x_for(kind,pairs,rows,tf):
    a=np.array([p['a'] for p in pairs]);b=np.array([p['b'] for p in pairs]);c=np.asarray(tf[a].multiply(tf[b]).sum(1)).reshape(-1)
    return feature(c,[rows[i]['words'] for i in a],[rows[i]['words'] for i in b],kind)

def metric(y,s,t):
    return dict(n=len(y),positive=int(np.sum(y)),auc=float(roc_auc_score(y,s)),ba=float(balanced_accuracy_score(y,s>=t)),f1=float(f1_score(y,s>=t)),brier=float(brier_score_loss(y,s)),predicted_positive=int(np.sum(s>=t)),confusion=confusion_matrix(y,s>=t,labels=[0,1]).tolist())

def grouped(pairs,s,t):
    y=np.array([p['label'] for p in pairs]);groups={}
    for condition in [f'{a}/{b}' for a,b in CONDITIONS]:
        ix=np.array([p['condition']==condition for p in pairs]);groups[condition]=metric(y[ix],s[ix],t)
    return dict(overall=metric(y,s,t),groups=groups,macro_ba=float(np.mean([v['ba'] for v in groups.values()])),worst_ba=float(min(v['ba'] for v in groups.values())),macro_auc=float(np.mean([v['auc'] for v in groups.values()])),threshold=t)

def validate():
    m=read(DATA/'manifest.json');assert digest(DATA/'records.json')==m['records_sha256'];rows=read(DATA/'records.json')
    authors={s:{r['author'] for r in rows if r['split']==s} for s in m['summary']}
    for a,b in itertools.combinations(authors,2):assert not authors[a]&authors[b]
    for split,h in m['pairs_sha256'].items():
        assert digest(DATA/f'{split}_pairs.json')==h
        for p in read(DATA/f'{split}_pairs.json'):
            a,b=rows[p['a']],rows[p['b']];assert a['split']==b['split']==split and a['work_group']!=b['work_group'];assert p['label']==int(a['author']==b['author'])
    return rows

def fit():
    if (OUT/'selection.json').exists():raise RuntimeError('Selection already frozen')
    rows=validate();train=read(DATA/'train_pairs.json');val=read(DATA/'validation_pairs.json');y=np.array([p['label'] for p in train])
    vector=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=40000,sublinear_tf=True)
    vector.fit([r['text'] for r in rows if r['split']=='train' and r['target']==500]);tf=vector.transform([r['text'] for r in rows]);joblib.dump(vector,OUT/'vectorizer.joblib')
    oldvec=joblib.load(OLD_OUT/'vectorizer.joblib');oldtf=oldvec.transform([r['text'] for r in rows]);legacy=joblib.load(OLD_OUT/'tfidf.joblib')
    summaries={};training={};pred={}
    for kind in METHODS:
        if kind=='legacy':clf=legacy['classifier'];t=legacy['threshold'];xt=x_for('pooled',train,rows,oldtf);xv=x_for('pooled',val,rows,oldtf)
        else:
            xt=x_for(kind,train,rows,tf);xv=x_for(kind,val,rows,tf);clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000,random_state=42));clf.fit(xt,y);t=.5
            joblib.dump(dict(kind=kind,classifier=clf,threshold=t),OUT/f'{kind}.joblib')
        s=clf.predict_proba(xv)[:,1];summaries[kind]=grouped(val,s,t);training[kind]=grouped(train,clf.predict_proba(xt)[:,1],t);pred[kind]=s.tolist()
        print('VALIDATION',kind,'macro BA',round(summaries[kind]['macro_ba'],4),'worst',round(summaries[kind]['worst_ba'],4),'macro AUC',round(summaries[kind]['macro_auc'],4),flush=True)
    selected=max(METHODS,key=lambda k:summaries[k]['macro_ba'])
    enable=selected!='legacy' and summaries[selected]['macro_ba']-summaries['legacy']['macro_ba']>=.02 and summaries[selected]['worst_ba']>=summaries['legacy']['worst_ba']
    save(OUT/'selection.json',dict(selected=selected,expanded_demo_enabled=enable,validation=summaries,training=training,
        model_hashes={name:digest(OUT/name) for name in ['vectorizer.joblib','pooled.joblib','length_aware.joblib']},
        legacy_hashes={name:digest(OLD_OUT/name) for name in ['vectorizer.joblib','tfidf.joblib']}))
    save(OUT/'validation_predictions.json',dict(pairs=val,scores=pred));print('Selected',selected,'expanded demo',enable,flush=True)

def evaluate():
    if (OUT/'evaluation.json').exists():raise RuntimeError('Already evaluated; do not tune')
    rows=validate();sel=read(OUT/'selection.json')
    for name,h in sel['model_hashes'].items():assert digest(OUT/name)==h
    for name,h in sel['legacy_hashes'].items():assert digest(OLD_OUT/name)==h
    vector=joblib.load(OUT/'vectorizer.joblib');tf=vector.transform([r['text'] for r in rows]);oldtf=joblib.load(OLD_OUT/'vectorizer.joblib').transform([r['text'] for r in rows]);result={};sensitivity={}
    for split in ['test','external']:
        pairs=read(DATA/f'{split}_pairs.json');result[split]={};pred={};sensitivity[split]={}
        for kind in METHODS:
            bundle=joblib.load(OLD_OUT/'tfidf.joblib') if kind=='legacy' else joblib.load(OUT/f'{kind}.joblib')
            s=bundle['classifier'].predict_proba(x_for('pooled' if kind=='legacy' else kind,pairs,rows,oldtf if kind=='legacy' else tf))[:,1];t=bundle['threshold']
            result[split][kind]=grouped(pairs,s,t);pred[kind]=s.tolist();sensitivity[split][kind]=[]
            for author in sorted({r['author'] for r in rows if r['split']==split}):
                ix=np.array([author not in [rows[p['a']]['author'],rows[p['b']]['author']] for p in pairs]);pp=[p for p,k in zip(pairs,ix) if k]
                if len({p['label'] for p in pp})==2:sensitivity[split][kind].append(dict(omitted_author=author,**grouped(pp,s[ix],t)))
            print(split,kind,'macro BA',round(result[split][kind]['macro_ba'],4),'worst',round(result[split][kind]['worst_ba'],4),'macro AUC',round(result[split][kind]['macro_auc'],4),flush=True)
        save(OUT/f'{split}_predictions.json',dict(pairs=pairs,scores=pred))
    save(OUT/'evaluation.json',dict(selected=sel['selected'],results=result,sensitivity=sensitivity,note='Both cohorts previously inspected; new lengths and source fragments are not independent author replication.'))

def cv():
    """Five held-author folds inside training data; diagnostic, never selection."""
    if (OUT/'training_author_cv.json').exists():raise RuntimeError('CV already computed')
    rows=validate();pairs=read(DATA/'train_pairs.json');authors=sorted({r['author'] for r in rows if r['split']=='train'});random.Random(18225).shuffle(authors);folds=[authors[i::5] for i in range(5)];out=[]
    for fold,held in enumerate(folds):
        tr=[p for p in pairs if all(rows[p[k]]['author'] not in held for k in ['a','b'])];va=[p for p in pairs if all(rows[p[k]]['author'] in held for k in ['a','b'])]
        if len({p['label'] for p in va})<2:out.append(dict(fold=fold,held=held,skipped='Missing a class'));continue
        vector=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=40000,sublinear_tf=True)
        vector.fit([r['text'] for r in rows if r['split']=='train' and r['target']==500 and r['author'] not in held]);tf=vector.transform([r['text'] for r in rows]);res={}
        for kind in ['pooled','length_aware']:
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=3000,random_state=42));clf.fit(x_for(kind,tr,rows,tf),[p['label'] for p in tr]);s=clf.predict_proba(x_for(kind,va,rows,tf))[:,1];res[kind]=grouped(va,s,.5)
        out.append(dict(fold=fold,held=held,train_pair_variants=len(tr),validation_pair_variants=len(va),results=res));print('CV fold',fold,{k:round(v['macro_ba'],4) for k,v in res.items()},flush=True)
    save(OUT/'training_author_cv.json',out)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True);p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','prepare','fit','evaluate','cv']);a=p.parse_args();globals()[a.stage]()
