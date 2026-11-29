"""Compare two texts using the configured hybrid feature extractor."""
import argparse
from pathlib import Path
from profile_hybrid import Hybrid,OUT,FEATURES
from profile_pilot import save_json
from compare_profile_pilot import LOCAL_NAMES

TEXT_A='Я вошёл в комнату, закрыл дверь и подумал о вчерашнем разговоре. Затем решил написать сестре.'
TEXT_B='На улице стоял человек в сером пальто. Начальник велел ему немедленно вернуться на работу.'
METHOD_NAMES={'old_rules':'словарь','context_rules':'контекстные правила','v2_frozen':'MiniLM + классификатор','v2_finetune_s42':'дообученный MiniLM'}

def compare(a,b,device=None,explain=True):
    model=Hybrid(device);reports=[model.document(t,explain=explain) for t in [a,b]]
    print('А:',a,'\nБ:',b,'\n\nГибрид по 8 признакам; выбор обработчиков зафиксирован по валидации.')
    for x,y in zip(reports[0]['features'],reports[1]['features']):
        q=x['quality'] or {};quality=f"BA={q['balanced_accuracy']:.2f}, F1={q['f1']:.2f}, n={q['n']}" if q.get('eligible') else 'мало данных для оценки'
        print(f"\n{x['id']:2}. {LOCAL_NAMES[x['id']]} | {METHOD_NAMES[x['method']]}")
        print(f"    А={x['mean_score']:.3f}; Б={y['mean_score']:.3f}; Δ(Б−А)={y['mean_score']-x['mean_score']:+.3f} | тест: {quality}")
        if explain:
            for side,row in [('А',x),('Б',y)]:
                basis=row['basis'];print(f"    {side}: {basis['explanation']}.")
                for cue in basis['evidence'][:1]:
                    effect=f"; изменение при удалении {cue['score_change']:+.3f}" if 'score_change' in cue else ''
                    print(f"       «{cue['text']}»{effect}")
                if not basis['evidence']:
                    for cue in basis['excluded'][:1]:print(f"       Исключено: «{cue['text']}» — {cue['reason']}")
    print(f"\nОкон обработано: А={len(reports[0]['chunks'])}, Б={len(reports[1]['chunks'])}. Текст не обрезан.")
    print('Оценки разных компонентов не являются общей шкалой вероятностей. Остальные44признака не вычисляются.')
    print('Общее авторство здесь не оценивается. Для длинных текстов основание относится к окну с наибольшей оценкой признака.')
    # Rule matches and classifier scores have different scales.
    comparable=[(x,y) for x,y in zip(reports[0]['features'],reports[1]['features']) if x['total_windows']==y['total_windows']==1]
    union=sum(max(int(x['mean_score']>=.5),int(y['mean_score']>=.5)) for x,y in comparable)
    intersection=sum(min(int(x['mean_score']>=.5),int(y['mean_score']>=.5)) for x,y in comparable)
    return dict(version='profile_hybrid_v1',a=reports[0],b=reports[1],
        binary_jaccard_diagnostic=intersection/union if union else None,
        diagnostic_comparable_features=len(comparable),same_author_probability=None,
        caveat='Binary Jaccard is diagnostic overlap of thresholded predictions, not calibrated similarity or authorship probability.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a',default=TEXT_A);parser.add_argument('--b',default=TEXT_B)
    parser.add_argument('--a-file',type=Path);parser.add_argument('--b-file',type=Path)
    parser.add_argument('--device',choices=['cpu','cuda']);parser.add_argument('--brief',action='store_true')
    parser.add_argument('--output',type=Path,default=OUT/'last_comparison.json')
    args=parser.parse_args();a=args.a_file.read_text(encoding='utf-8') if args.a_file else args.a;b=args.b_file.read_text(encoding='utf-8') if args.b_file else args.b
    result=compare(a,b,args.device,not args.brief);save_json(args.output,result);print('\nСохранено:',args.output)

if __name__=='__main__':main()
