"""Inference for the symmetric authorship classifier."""
import argparse,json
from pathlib import Path
import joblib,numpy as np
from author_style_v2 import ROOT,read,features,sha
from author_length_v1 import WORD
from author_distance_v3 import compression

TEXT_A=''
TEXT_B=''
MODEL=ROOT/'results/author_cv_v7_symmetric'

def predict(a,b):
    texts=[a,b];counts=[len(WORD.findall(t)) for t in texts]
    if min(counts)==0:raise ValueError('Оба текста должны содержать русские слова.')
    sel=read(MODEL/'selection.json')
    for file,key in [('model.joblib','model_sha256'),('vectorizers.joblib','vectorizers_sha256')]:
        if sha(MODEL/file)!=sel[key]:raise ValueError('Контрольная сумма модели не совпала: '+file)
    bundle=joblib.load(MODEL/'model.joblib');vv=joblib.load(MODEL/'vectorizers.joblib');arrays={k:v.transform(texts) for k,v in vv.items()};arrays['words']=np.array(counts);rows=[dict(text=t,words=n) for t,n in zip(texts,counts)];pairs=[dict(a=0,b=1),dict(a=1,b=0)];x=np.c_[features(pairs,arrays,'lexical'),compression(rows,pairs,symmetric=True)];scores=bundle['classifier'].predict_proba(x)[:,1];assert abs(scores[0]-scores[1])<1e-10
    # Training prefixes target100/250/500 but finish the last sentence (anchors<=650).
    supported=all(100<=n<=600 for n in counts)
    return dict(words=counts,score=float(scores[0]),threshold=bundle['threshold'],decision=bool(scores[0]>=bundle['threshold']) if supported else None,supported_length=supported,symmetry_difference=float(abs(scores[0]-scores[1])),independent_ba=.6227777777777778,scope='Литературная русская проза; это оценка классификатора, не вероятность авторства.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--a');p.add_argument('--b');p.add_argument('--a-file');p.add_argument('--b-file');p.add_argument('--example',action='store_true');p.add_argument('--json-out');args=p.parse_args()
    a=Path(args.a_file).read_text(encoding='utf-8-sig') if args.a_file else args.a or TEXT_A;b=Path(args.b_file).read_text(encoding='utf-8-sig') if args.b_file else args.b or TEXT_B
    if args.example:
        rows=read(ROOT/'data/author_length_v1/records.json');pairs=read(ROOT/'data/author_cv_v7_symmetric/pairs.json');pair=next(x for x in pairs if x['condition']=='500/500');a=rows[pair['a']]['text'];b=rows[pair['b']]['text'];print('Пример из материала разработки, не дополнительный тест качества.')
    if not a or not b:p.error('Укажите TEXT_A/TEXT_B в коде, два файла или --example.')
    r=predict(a,b);print('Слов в текстах:',*r['words']);print(f"Оценка модели: {r['score']:.3f}; порог: {r['threshold']:.3f}.")
    if r['decision'] is None:print('Длина вне рабочего диапазона 100–600 слов: бинарный вывод не показан.')
    else:print('Вывод модели:', 'один автор' if r['decision'] else 'разные авторы')
    print('На отложенном наборе BA=0,623. Цель 0,70 пока не достигнута.');print(r['scope'])
    if args.json_out:Path(args.json_out).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
