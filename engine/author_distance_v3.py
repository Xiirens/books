"""Compression and reference-cohort normalized distances. Development labels only."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import zlib,bz2,time
from concurrent.futures import ThreadPoolExecutor
import joblib,numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from author_style_v2 import ROOT,DATA,read,save,features,metrics,threshold,sha
OUT=ROOT/'results/author_distance_v3';OUT.mkdir(exist_ok=True)

def compression(rows,pairs,symmetric=False):
    texts=[' '.join(r['text'].lower().split()).encode() for r in rows];sizes=[len(zlib.compress(x,6)) for x in texts];bz=[len(bz2.compress(x,compresslevel=5)) for x in texts]
    def one(p):
        ia,ib=p['a'],p['b'];a,b=texts[ia],texts[ib];ca,cb=sizes[ia],sizes[ib];cab=(len(zlib.compress(a+b,6))+len(zlib.compress(b+a,6)))/2
        za=zlib.compressobj(level=6,zdict=a[-32768:]);zb=zlib.compressobj(level=6,zdict=b[-32768:]);condb=len(za.compress(b)+za.flush());conda=len(zb.compress(a)+zb.flush());cabz=len(bz2.compress(a+b,compresslevel=5))
        if symmetric:cabz=(cabz+len(bz2.compress(b+a,compresslevel=5)))/2
        return [(cab-min(ca,cb))/max(ca,cb),(cabz-min(bz[ia],bz[ib]))/max(bz[ia],bz[ib]),conda/ca,condb/cb,(conda/ca+condb/cb)/2,abs(conda/ca-condb/cb),min(ca/len(a),cb/len(b)),max(ca/len(a),cb/len(b))]
    with ThreadPoolExecutor(max_workers=4) as ex:x=np.array(list(ex.map(one,pairs)))
    # Ensure symmetry: two directional conditionals represented by min/max.
    x[:,2:4]=np.sort(x[:,2:4],axis=1);return x

def cohort_features(rows,pairs,arrays,reference=None):
    ref=[i for i,r in enumerate(rows) if r['split']=='train' and r['target']==500] if reference is None else reference
    a=np.array([p['a'] for p in pairs]);b=np.array([p['b'] for p in pairs]);cols=[]
    for name in ['char','word','mfw','pos','skeleton']:
        z=arrays[name];bg=(z@z[ref].T).toarray();co=np.asarray(z[a].multiply(z[b]).sum(1)).ravel();mu=[];sd=[];q=[]
        for i,row in enumerate(rows):
            mask=[rows[r]['author']!=row['author'] for r in ref] if row['split']=='train' else np.ones(len(ref),bool)
            vals=bg[i,mask];mu.append(vals.mean());sd.append(vals.std()+1e-6);q.append(np.quantile(vals,.95))
        mu=np.array(mu);sd=np.array(sd);q=np.array(q);cols.extend([(co-(mu[a]+mu[b])/2)[:,None],((co-mu[a])/sd[a]+(co-mu[b])/sd[b])[:,None],(co-np.maximum(q[a],q[b]))[:,None]])
    return np.concatenate(cols,axis=1)

def main():
    if (OUT/'selection.json').exists():raise RuntimeError('Selection frozen')
    save(OUT/'protocol.json',dict(views=['cohort-adjusted text similarities','zlib+bzip2 normalized compression','zlib conditional dictionary compression'],reference='Training500wordanchors; exclude own author for training texts; all references for validation.',
        models='LR C .01,.1,1; HGB leaves7,15,31 with l2=10 and150iterations; each added to lexical features, and full style features',selection='Validation macroBA, one threshold across lengths on101quantiles; test not used',code_sha256=sha(ROOT/'author_distance_v3.py')))
    allrows=read(DATA/'records.json');ix=[i for i,r in enumerate(allrows) if r['split'] in ['train','validation']];mapping={v:i for i,v in enumerate(ix)};rows=[allrows[i] for i in ix];pairs={s:[dict(p,a=mapping[p['a']],b=mapping[p['b']]) for p in read(DATA/f'{s}_pairs.json')] for s in ['train','validation']};arrays=joblib.load(ROOT/'results/author_style_v2/development_features.joblib')
    inputs={}
    for split,pp in pairs.items():
        cp=OUT/(split+'_distance.npy')
        if cp.exists():dist=np.load(cp)
        else:dist=np.c_[compression(rows,pp),cohort_features(rows,pp,arrays)];np.save(cp,dist)
        inputs[split]={kind:np.c_[features(pp,arrays,kind),dist] for kind in ['lexical','combined']};print('Features ready',split,flush=True)
    results={};preds={};best=-1;winner=None
    for kind in ['lexical','combined']:
        configs=[(f'lr{c}',make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=3000))) for c in [.01,.1,1]]+[(f'hgb{l}',HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=l,min_samples_leaf=80,l2_regularization=10,learning_rate=.05,early_stopping=False,random_state=42)) for l in [7,15,31]]
        for name,clf in configs:
            name=kind+'_'+name;clf.fit(inputs['train'][kind],[p['label'] for p in pairs['train']]);s=clf.predict_proba(inputs['validation'][kind])[:,1];t=threshold(pairs['validation'],s);m=metrics(pairs['validation'],s,t);results[name]=m;preds[name]=s.tolist();joblib.dump(dict(classifier=clf,kind=kind,threshold=t),OUT/(name+'.joblib'));print(name,'BA',round(m['macro_ba'],4),'AUC',round(m['auc'],4),flush=True)
            if m['macro_ba']>best:best=m['macro_ba'];winner=name
    save(OUT/'validation.json',results);save(OUT/'validation_predictions.json',dict(pairs=pairs['validation'],scores=preds));save(OUT/'selection.json',dict(selected=winner,validation_macro_ba=best,model_sha256=sha(OUT/(winner+'.joblib'))))
if __name__=='__main__':main()
