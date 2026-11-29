"""Authorship development using fixed train/validation splits; no test access in fit()."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
from pathlib import Path
import re,json,hashlib,functools,time,argparse
import joblib,numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier,ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score,roc_auc_score,confusion_matrix
from authorship import text_statistics,FUNCTION_WORDS
from author_length_v1 import WORD,CONDITIONS

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'data/author_length_v1';OUT=ROOT/'results/author_style_v2';OUT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
TOKEN=re.compile(r'[а-яё]+|[.!?,;:—–«»()]',re.I)

class Representation:
    def __init__(self):self.vectors={};self.stats_scaler=StandardScaler();self.morph_cache={}
    def annotated(self,text):
        import pymorphy3
        if not hasattr(self,'morph'):self.morph=pymorphy3.MorphAnalyzer()
        words=[];skeleton=[]
        for w in TOKEN.findall(text.lower()):
            if not WORD.fullmatch(w):words.append('P_'+str(ord(w)));skeleton.append('P_'+str(ord(w)));continue
            if w not in self.morph_cache:
                p=self.morph.parse(w)[0];pos=p.tag.POS or 'UNK';tags=[pos]+[str(v) for v in [p.tag.tense,p.tag.person,p.tag.case] if v]
                self.morph_cache[w]=('_'.join(tags),p.normal_form)
            tag,lemma=self.morph_cache[w];words.append(tag);skeleton.append(lemma if w in FUNCTION_WORDS else tag)
        return ' '.join(words),' '.join(skeleton)
    def stats(self,text):
        w=WORD.findall(text);n=max(1,len(w));lens=np.array([len(x) for x in w]);hist=np.array([np.mean(lens==i) for i in range(1,16)]+[np.mean(lens>15)]) if len(lens) else np.zeros(16)
        return np.r_[text_statistics(text),hist]
    def transform(self,texts,fit=False):
        ann=[self.annotated(t) for t in texts];views={'char':texts,'word':texts,'mfw':texts,'pos':[x[0] for x in ann],'skeleton':[x[1] for x in ann]}
        if fit:
            self.vectors={
                'char':TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=3,max_features=60000,sublinear_tf=True),
                'word':TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=30000,sublinear_tf=True,token_pattern=r'(?u)\b[а-яё]+\b'),
                'mfw':TfidfVectorizer(max_features=500,min_df=3,use_idf=False,token_pattern=r'(?u)\b[а-яё]+\b'),
                'pos':TfidfVectorizer(ngram_range=(1,3),min_df=3,max_features=12000,sublinear_tf=True,token_pattern=r'(?u)\S+'),
                'skeleton':TfidfVectorizer(ngram_range=(1,3),min_df=3,max_features=16000,sublinear_tf=True,token_pattern=r'(?u)\S+')}
        arrays={k:(self.vectors[k].fit_transform(v) if fit else self.vectors[k].transform(v)) for k,v in views.items()}
        stats=np.stack([self.stats(t) for t in texts]);arrays['style']=self.stats_scaler.fit_transform(stats) if fit else self.stats_scaler.transform(stats)
        arrays['words']=np.array([len(WORD.findall(t)) for t in texts]);return arrays
    def __getstate__(self):return {k:v for k,v in self.__dict__.items() if k!='morph'}

def features(pairs,arrays,kind):
    a=np.array([r['a'] for r in pairs]);b=np.array([r['b'] for r in pairs]);na=arrays['words'][a];nb=arrays['words'][b];m=(np.log(na)+np.log(nb))/2;r=np.abs(np.log(na)-np.log(nb));cols=[m[:,None],r[:,None],(1/np.sqrt(na*nb))[:,None]]
    keys=['char','word','mfw','pos','skeleton'] if kind=='combined' else (['char','word'] if kind=='lexical' else ['mfw','pos','skeleton'])
    for k in keys:
        z=arrays[k];co=np.asarray(z[a].multiply(z[b]).sum(1)).ravel();cols.extend([co[:,None],(co*m)[:,None],(co*r)[:,None]])
        if k in ['mfw','pos','skeleton']:
            delta=z[a]-z[b];cols.append(np.asarray(abs(delta).sum(1)).reshape(-1,1))
    if kind!='lexical':
        da=np.abs(arrays['style'][a]-arrays['style'][b]);cols.extend([da,np.mean(da,axis=1)[:,None],np.sqrt(np.mean(da**2,axis=1))[:,None]])
    return np.concatenate(cols,axis=1)

def metrics(pairs,s,t):
    y=np.array([p['label'] for p in pairs]);groups={}
    for c in sorted({p['condition'] for p in pairs}):
        ix=np.array([p['condition']==c for p in pairs]);groups[c]=dict(ba=float(balanced_accuracy_score(y[ix],s[ix]>=t)),auc=float(roc_auc_score(y[ix],s[ix])))
    return dict(ba=float(balanced_accuracy_score(y,s>=t)),auc=float(roc_auc_score(y,s)),macro_ba=float(np.mean([v['ba'] for v in groups.values()])),worst_ba=min(v['ba'] for v in groups.values()),groups=groups,threshold=float(t),confusion=confusion_matrix(y,s>=t).tolist())

def threshold(pairs,s):
    # Equal positive/negative counts in all six length conditions: overall BA == macro BA.
    y=np.array([p['label'] for p in pairs]);tt=np.unique(np.r_[.5,np.quantile(s,np.linspace(0,1,101))]);vals=[balanced_accuracy_score(y,s>=t) for t in tt];best=max(vals)
    return min([float(t) for t,v in zip(tt,vals) if v==best],key=lambda t:abs(t-.5))

def freeze():
    p=OUT/'protocol.json'
    if p.exists():return
    save(p,dict(target='macro balanced accuracy >=0.70 across fixed six length conditions; no switch to easier length cohort',
        development='Existing15train/6validationauthors; old6test and3external authors are reused diagnostic cohorts, not fresh proof.',
        representations=['char2-5','word1-2','500frequent word frequencies','POS+morphology1-3','functionword+POS skeleton1-3','punctuation/function-word/length statistics'],
        morphology='pymorphy3 first parse, no contextual disambiguation; no gold POS claims',
        models='For each lexical/style/combined: logistic C=.01,.1,1; HistGradientBoosting max_leaf_nodes7,15; ExtraTrees300/min_leaf20',
        thresholds='Max validation BA on101 score quantiles incl0.5; single threshold across lengths; tie nearest0.5',
        selection='Max validation macroBA; tie simpler earlier candidate; all candidates recorded. No fitting on previous test/external.',
        independent_test='To be collected before final evaluation: new authors and distinct works, prose, frozen length protocol. No candidate evaluation on that cohort before model freeze.',
        data_sha256=sha(DATA/'records.json'),code_sha256=sha(Path(__file__))))

def fit():
    freeze()
    if (OUT/'selection.json').exists():raise RuntimeError('Selection already frozen')
    rows_all=read(DATA/'records.json');old_ix=[i for i,r in enumerate(rows_all) if r['split'] in ['train','validation']];mapping={v:i for i,v in enumerate(old_ix)};rows=[rows_all[i] for i in old_ix]
    pairs={s:[dict(p,a=mapping[p['a']],b=mapping[p['b']]) for p in read(DATA/f'{s}_pairs.json')] for s in ['train','validation']}
    cache=OUT/'development_features.joblib'
    if cache.exists():arrays=joblib.load(cache)
    else:
        rep=Representation();fit_text=[r['text'] for r in rows if r['split']=='train' and r['target']==500];rep.transform(fit_text,fit=True);arrays=rep.transform([r['text'] for r in rows]);joblib.dump(rep,OUT/'representation.joblib');joblib.dump(arrays,cache)
    summaries={};scores={};winner=None;best=-1;start=time.time()
    for kind in ['lexical','style','combined']:
        xt=features(pairs['train'],arrays,kind);xv=features(pairs['validation'],arrays,kind);y=[p['label'] for p in pairs['train']]
        configs=[(f'lr{c}',make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=3000))) for c in [.01,.1,1]]
        configs += [(f'hgb{leaf}',HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=leaf,min_samples_leaf=80,l2_regularization=10,learning_rate=.05,early_stopping=False,random_state=42)) for leaf in [7,15]]
        configs += [('trees',ExtraTreesClassifier(n_estimators=300,min_samples_leaf=20,max_features=.7,n_jobs=4,random_state=42))]
        for name,clf in configs:
            name=kind+'_'+name;clf.fit(xt,y);s=clf.predict_proba(xv)[:,1];t=threshold(pairs['validation'],s);m=metrics(pairs['validation'],s,t);summaries[name]=m;scores[name]=s.tolist();joblib.dump(dict(classifier=clf,kind=kind,threshold=t),OUT/(name+'.joblib'))
            print(name,'validation BA',round(m['macro_ba'],4),'AUC',round(m['auc'],4),flush=True)
            if m['macro_ba']>best:best=m['macro_ba'];winner=name
    save(OUT/'validation.json',summaries);save(OUT/'validation_predictions.json',dict(pairs=pairs['validation'],scores=scores));save(OUT/'selection.json',dict(selected=winner,validation_macro_ba=best,seconds=time.time()-start,model_sha256=sha(OUT/(winner+'.joblib')),representation_sha256=sha(OUT/'representation.joblib')))
    print('SELECTED',winner,best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','fit']);a=p.parse_args();globals()[a.stage]()
