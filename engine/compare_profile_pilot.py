"""Two-text demonstration: local8-feature model or cached52-feature annotations."""
import argparse
from pathlib import Path
from profile_pilot import DATA, RESULTS, ROOT, read_json, save_json, compare_profiles, prepare_request, text_hash

# Edit these two strings, then run: .\.venv\Scripts\python.exe compare_profile_pilot.py
TEXT_A = 'Я вошёл в комнату, закрыл дверь и подумал о вчерашнем разговоре. Затем решил написать сестре.'
TEXT_B = 'На улице стоял человек в сером пальто. Начальник велел ему немедленно вернуться на работу.'
LOCAL_NAMES={1:'Верх',4:'Локусы (места)',5:'Порталы (границы и переходы)',12:'Речь',18:'Supra (внешность и одежда)',19:'In* (мысли и переживания)',39:'Принятие решения',40:'Внешняя обусловленность'}


def show_annotated(ids):
    profiles = {r['id']:r for r in read_json(RESULTS/'profiles.json')}
    a,b = [profiles[key] for key in ids]
    if any(text_hash(r['text']) != r['text_sha256'] for r in [a,b]):
        raise ValueError('Текст изменён после разметки; сохранённый профиль устарел.')
    schema = read_json(DATA/'schema.json')
    comparison = compare_profiles(a,b)
    print('Источник: сохранённая независимая разметка двух субагентов. Это не вывод локальной нейросети.')
    print('\nА:',a['text'],'\n\nБ:',b['text'])
    for fa,fb,spec in zip(a['features'],b['features'],schema):
        def label(value):return '?' if value is None else str(value)
        print(f"{spec['id']:2} {spec['name']:<29} А={label(fa['value'])} Б={label(fb['value'])}")
        if fa['value'] != fb['value'] or fa['value'] is None or fb['value'] is None:
            for name,f in [('А',fa),('Б',fb)]:
                for ann in f['annotations']:
                    if f['value'] is None:
                        print(f"   {name}, {ann['annotator']}, {label(ann['value'])}: «{ann['evidence']}» — {ann['reason'] or 'Признак не отмечен.'}")
                    elif ann['evidence']:
                        print(f"   {name}, {ann['annotator']}: «{ann['evidence']}» — {ann['reason']}")
                        break
    print(f"\nСопоставимо: {comparison['comparable_features']}/52 признаков.")
    print('Jaccard:', comparison['jaccard'])
    print(comparison['interpretation'])
    result=dict(mode='cached_assistant52',text_a_id=a['id'],text_b_id=b['id'],comparison=comparison)
    return result


def show_local(text_a,text_b,device=None,explain=False,model_name=None):
    from profile_student import Predictor,OUT,FEATURES
    import numpy as np
    model=Predictor(name=model_name,device=device)
    a,b=[model.predict_document(text) for text in [text_a,text_b]]
    schema={r['id']:r for r in read_json(DATA/'schema.json')}
    test_path=OUT/'test.json'
    audit={r['id']:r for r in read_json(test_path)[model.name]['features']} if test_path.exists() else {}
    print('А:',text_a,'\nБ:',text_b)
    print(f'\nЛокальная модель: {model.version}/{model.name}; реализовано 8 из 52 признаков.')
    if model.name=='rules':
        print('Это словарные правила: бинарные срабатывания, не выход нейросети.')
    for j,key in enumerate(FEATURES):
        pa,pb=a['mean_scores'][j],b['mean_scores'][j]
        quality=audit.get(key,{})
        note=''
        if quality and (not quality['eligible'] or quality['positive']<5 or quality['negative']<5):
            note=' | мало примеров для оценки качества'
        elif quality and quality['balanced_accuracy'] is not None and quality['balanced_accuracy']<.6:
            note=' | слабое различение на тесте'
        print(f"{key:2} {LOCAL_NAMES[key]:<29} А={pa:.3f} Б={pb:.3f} Δ(Б−А)={pb-pa:+.3f}{note}")
    pa,pb=np.array(a['mean_scores']),np.array(b['mean_scores'])
    denominator=np.maximum(pa,pb).sum()
    similarity=float(np.minimum(pa,pb).sum()/denominator) if denominator>0 else None
    print(f'\nОбработано окон: А={len(a["chunks"])}, Б={len(b["chunks"])}. Текст не обрезан.')
    print('Soft Jaccard по 8 выходам:',f'{similarity:.3f}' if similarity is not None else 'не определён')
    print('Это сходство выходов модели, не вероятность одного автора. Остальные 44 признака здесь не вычисляются.')
    print(a['interpretation'])
    result=dict(mode='local8',version=model.version,model=model.name,a=a,b=b,soft_jaccard=similarity,same_author_probability=None)
    if explain:
        from razdel import sentenize
        effects=[]
        for side,original in [('А',a),('Б',b)]:
            text=original['text']
            for sentence in list(sentenize(text))[:12]:
                remaining=(text[:sentence.start]+' '+text[sentence.stop:]).strip()
                if not remaining:continue
                changed=model.predict_document(remaining)
                delta=np.array(original['mean_scores'])-np.array(changed['mean_scores'])
                top=np.argsort(np.abs(delta))[-3:][::-1]
                item=dict(side=side,removed=sentence.text,effects=[dict(id=FEATURES[j],change=float(delta[j])) for j in top])
                effects.append(item)
                print(f"\nУдаляем из {side}: «{sentence.text}»")
                print('; '.join(f"{schema[FEATURES[j]]['name']}: {delta[j]:+.3f}" for j in top))
        result['occlusion']=effects
        print('Изменение при удалении предложения — чувствительность модели; оно не доказывает правильность признака.')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a',default=TEXT_A)
    parser.add_argument('--b',default=TEXT_B)
    parser.add_argument('--a-file',type=Path)
    parser.add_argument('--b-file',type=Path)
    parser.add_argument('--profiles',nargs=2,metavar=('ID_A','ID_B'),help='Compare two cached52-feature profiles, e.g. p001 p002')
    parser.add_argument('--list-profiles',action='store_true',help='List available annotated texts with source titles')
    parser.add_argument('--prepare',action='store_true',help='Export requests for independent full52-feature annotation; no API call')
    parser.add_argument('--device',choices=['cpu','cuda'])
    parser.add_argument('--explain',action='store_true')
    parser.add_argument('--model',choices=['rules','tfidf','frozen','finetune_s42','finetune_s43','finetune_s44'],help='Explicit experimental variant; default is selected on validation')
    parser.add_argument('--version',choices=['profile_student_v1','profile_student_v2'],default=None)
    parser.add_argument('--output',type=Path,default=RESULTS/'last_comparison.json')
    args=parser.parse_args()
    if args.version:
        import os
        os.environ['VKR_PROFILE_STUDENT_VERSION']=args.version
    if args.list_profiles:
        for row in read_json(DATA/'corpus_private.json'):
            print(f"{row['id']} | {row['author']} | {row['title']} | {row['words']} слов")
        return
    a=args.a_file.read_text(encoding='utf-8') if args.a_file else args.a
    b=args.b_file.read_text(encoding='utf-8') if args.b_file else args.b
    if args.prepare:
        folder=RESULTS/'requests'
        for key,text in [('A',a),('B',b)]:
            prepare_request(text,key,folder/f'{key}.json')
        print('Задания для разметки52признаков сохранены:',folder)
        print('Новая LLM-разметка не выполнена. Эти запросы нужно передать разметчикам отдельно.')
        return
    result=show_annotated(args.profiles) if args.profiles else show_local(a,b,args.device,args.explain,args.model)
    save_json(args.output,result)
    print('\nРезультат сохранён:',args.output)


if __name__=='__main__':
    main()
