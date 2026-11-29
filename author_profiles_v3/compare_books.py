"""Compare structural measurements of two books."""
import argparse
import json
from pathlib import Path
from book_io import read_book
from structural_profile import extract,sample_windows,WORD
from profile_distances import structural_distance

LABELS={'word_length_mean':'Средняя длина слова, букв',
        'sentence_words_mean':'Средняя длина предложения, слов',
        'paragraph_words_mean':'Средняя длина абзаца, слов',
        'dialogue_paragraph_fraction':'Доля абзацев с маркером диалога',
        'punct_question_per_word':'Вопросительные знаки на слово',
        'punct_exclamation_per_word':'Восклицательные знаки на слово',
        'pos_NOUN':'Доля существительных',
        'pos_VERB':'Доля личных форм глагола',
        'pos_ADJF':'Доля полных прилагательных',
        'finite_verb_past_fraction':'Прошедшее среди личных форм глагола'}

def compare(a,b,budget,encoding='utf-8-sig',scaler=None):
    results=[]
    for path in [a,b]:
        text,origin=read_book(path,encoding)
        if len(WORD.findall(text))<budget:
            raise ValueError(f'{path}: недостаточно слов для фиксированного бюджета {budget}')
        windows=sample_windows(text,budget)
        profile=extract(windows)
        results.append(dict(origin=origin,profile=profile,windows=[{k:v for k,v in w.items() if k!='text'} for w in windows]))
    x,y=[r['profile']['features'] for r in results]
    differences=[dict(feature=k,label=LABELS.get(k,k),a=x[k],b=y[k],difference=y[k]-x[k] if x[k] is not None and y[k] is not None else None) for k in x]
    return dict(version='structural_book_comparison_v1',budget_words_per_book=budget,books=results,
        structural_distance=structural_distance(x,y,scaler) if scaler else None,
        differences=differences,semantic52_status='not inferred by this structural baseline; supplied annotations are a separate module',
        interpretation='Измерения описывают различия текстов. Расстояние не является вероятностью общего автора.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('book_a',type=Path);p.add_argument('book_b',type=Path)
    p.add_argument('--budget',type=int,default=1000)
    p.add_argument('--encoding',default='utf-8-sig');p.add_argument('--scaler',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    scaler=None
    if a.scaler:
        saved=json.loads(a.scaler.read_text(encoding='utf-8'));scaler=saved.get('scaler',saved)
    result=compare(a.book_a,a.book_b,a.budget,a.encoding,scaler)
    print(f'Проанализировано по {a.budget} слов из распределённых по тексту окон.\n')
    for d in result['differences']:
        if d['feature'] in LABELS:
            av='нет оценки' if d['a'] is None else f"{d['a']:.3f}"
            bv='нет оценки' if d['b'] is None else f"{d['b']:.3f}"
            print(f"{d['label']}: А={av}; Б={bv}")
    if result['structural_distance'] is not None:
        print(f"\nСтруктурное расстояние: {result['structural_distance']:.3f} (меньше — ближе).")
    print('\n'+result['interpretation'])
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
