"""Two-text demonstration of the working 14/15 feature detector."""
import argparse,re,json
import numpy as np
from agency_pilot import Predictor

TEXT_A='Анна сама предложила подготовить встречу. Она решила пригласить соседей.'
TEXT_B='Анне пришлось подготовить встречу. Ей приказали пригласить соседей.'

def fragments(text):
    parts=[p.strip() for p in re.split(r'(?<=[.!?])\s+',text.strip()) if p.strip()]
    if not parts:raise ValueError('Нужен непустой текст')
    return parts

def aggregate(scores):
    scores=np.asarray(scores)
    if scores.ndim!=2 or scores.shape[1]!=2 or not len(scores):raise ValueError('Expected nonempty N x 2 scores')
    return dict(mean_score=scores.mean(0).tolist(),positive_fraction=(scores>=.5).mean(0).tolist(),any_positive=(scores>=.5).any(0).astype(int).tolist(),max_score=scores.max(0).tolist())

def document(predictor,text):
    parts=fragments(text);scores=predictor.predict(parts)
    return dict(text=text,fragments=[dict(text=t,scores=s.tolist()) for t,s in zip(parts,scores)],**aggregate(scores))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--a',default=TEXT_A);p.add_argument('--b',default=TEXT_B);p.add_argument('--model');p.add_argument('--cpu',action='store_true');p.add_argument('--json',action='store_true');a=p.parse_args()
    model=Predictor(a.model,'cpu' if a.cpu else None)
    docs=[document(model,t) for t in [a.a,a.b]]
    if a.json:print(json.dumps(dict(model=model.name,documents=docs),ensure_ascii=False,indent=2))
    else:
        print('Модель:',model.name)
        for name,d in zip(['А','Б'],docs):
            print(name+':',d['text'])
            for j,label in enumerate(['14: самостоятельная инициатива','15: внешнее / неагенсное представление']):
                print(f"  {label}: средняя оценка {d['mean_score'][j]:.3f}; положительных фрагментов {d['positive_fraction'][j]:.2f}; хотя бы один {d['any_positive'][j]}")
        print('Рабочие определения; не вывод о личности автора. Средняя оценка, частота срабатываний и наличие хотя бы одного срабатывания — разные величины. Порог 0.5; отказ от ответа не обучен. Слишком длинные фрагменты отклоняются без обрезания.')
