"""Feature-wise routing with a fixed validation-selected configuration."""
import hashlib,os
import numpy as np
from pathlib import Path
from profile_pilot import ROOT,read_json
from profile_context_rules import profile as context_profile,FEATURES
from narrative_schema import rule_profile,CORE_IDS

DATA=ROOT/'data/profile_hybrid_v1'
OUT=ROOT/'results/profile_hybrid_v1'
METHODS=['old_rules','context_rules','v2_frozen','v2_finetune_s42']

class Components:
    def __init__(self,device=None):self.device=device;self.models={}
    def neural(self,name):
        if name not in self.models:
            os.environ['VKR_PROFILE_STUDENT_VERSION']='profile_student_v2'
            from profile_student import Predictor,VERSION
            if VERSION!='profile_student_v2':raise RuntimeError('Hybrid requires profile_student_v2; restart Python with that version.')
            self.models[name]=Predictor(name.removeprefix('v2_'),device=self.device)
        return self.models[name]
    def predict(self,name,texts):
        if name=='old_rules':return np.array([[r['labels'][CORE_IDS.index(k)] for k in FEATURES] for r in map(rule_profile,texts)],dtype=float)
        if name=='context_rules':return np.array([context_profile(t)['labels'] for t in texts],dtype=float)
        if name not in METHODS:raise ValueError(name)
        return self.neural(name).predict(texts)

class Hybrid:
    def __init__(self,device=None):
        self.selection=read_json(OUT/'selected.json');self.routes={int(k):v for k,v in self.selection['routes'].items()}
        for path,digest in self.selection['rule_sha256'].items():
            if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:raise RuntimeError('Rules changed after selection; use a new experiment version.')
        self.components=Components(device)
        self.quality={}
        if (OUT/'test.json').exists():self.quality={r['id']:r for r in read_json(OUT/'test.json')['hybrid']['features']}
        os.environ['VKR_PROFILE_STUDENT_VERSION']='profile_student_v2'
        from profile_student import Predictor
        self.chunker=Predictor('rules',device=device)
    def predict(self,texts):
        if not texts or any(not t.strip() for t in texts):raise ValueError('Нужны непустые тексты')
        scores={name:self.components.predict(name,texts) for name in sorted(set(self.routes.values()))}
        result=np.stack([scores[self.routes[k]][:,j] for j,k in enumerate(FEATURES)],axis=1)
        if not np.isfinite(result).all():raise RuntimeError('Nonfinite scores')
        return result
    def explain_window(self,text,scores,occlusion=True):
        context=context_profile(text);old=rule_profile(text);effects=[]
        if occlusion and any(name.startswith('v2_') for name in self.routes.values()):
            from razdel import sentenize
            for sentence in list(sentenize(text))[:8]:
                remaining=(text[:sentence.start]+' '+text[sentence.stop:]).strip()
                if remaining:
                    removed=self.predict([remaining])[0]
                    effects.append(dict(text=sentence.text,delta=np.asarray(scores)-removed))
        rows=[]
        for j,k in enumerate(FEATURES):
            method=self.routes[k];item=dict(id=k,method=method,score=float(scores[j]),quality=self.quality.get(k))
            if method=='context_rules':
                cues=context['evidence'][str(k)];excluded=context['excluded'][str(k)]
                item['basis']=dict(kind='rule_match' if cues else 'rule_no_match',evidence=cues[:3],excluded=excluded[:3],
                    explanation='Срабатывание конкретного правила' if cues else 'Положительных срабатываний нет; это не доказательство отсутствия признака')
            elif method=='old_rules':
                cues=old['evidence'][str(k)][:3]
                item['basis']=dict(kind='lexical_match' if cues else 'rule_no_match',evidence=cues,excluded=[],
                    explanation='Совпадение словарного/морфологического признака' if cues else 'Словарного совпадения нет; возможны пропущенные перефразировки')
            elif effects:
                strongest=max(effects,key=lambda r:abs(r['delta'][j]))
                item['basis']=dict(kind='sentence_occlusion',evidence=[dict(text=strongest['text'],score_change=float(strongest['delta'][j]))],excluded=[],
                    explanation='Чувствительность к удалению предложения; не доказательство правильности признака')
            else:
                item['basis']=dict(kind='model_output_only',evidence=[],excluded=[],
                    explanation='Выход модели по фрагменту; проверенного цитатного объяснения нет')
            rows.append(item)
        return rows
    def document(self,text,explain=True):
        chunked=self.chunker.predict_document(text)
        texts=[c['text'] for c in chunked['chunks']];scores=self.predict(texts)
        weights=np.array([c['tokens'] for c in chunked['chunks']])
        means=np.average(scores,axis=0,weights=weights)
        explanations=[];by_window={}
        for j,k in enumerate(FEATURES):
            ix=int(np.argmax(scores[:,j]))
            if ix not in by_window:by_window[ix]=self.explain_window(texts[ix],scores[ix],occlusion=explain)
            item=dict(by_window[ix][j]);item.update(mean_score=float(means[j]),max_score=float(scores[ix,j]),
                positive_window_fraction=float((scores[:,j]>=.5).mean()),evidence_window=ix,
                explanation_scope='highest_scoring_window',total_windows=len(texts))
            explanations.append(item)
        return dict(text=text,version='profile_hybrid_v1',features=explanations,
            chunks=[dict(text=t,scores=s.tolist(),tokens=int(w)) for t,s,w in zip(texts,scores,weights)],
            interpretation='Оценки разных компонентов не откалиброваны между собой. Для длинного текста показаны среднее и доля положительных окон; это не вероятность признака во всём тексте.')
