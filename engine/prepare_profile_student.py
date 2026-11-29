"""Author-disjoint real-text data for an eight-feature student model."""
import json
import random
from pathlib import Path
from profile_pilot import DATA, ROOT, save_json, read_json, text_hash

OUT = ROOT / 'data/profile_student_v1'
FEATURES = [1, 4, 5, 12, 18, 19, 39, 40]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'manifest.json').exists():
        print('Dataset is locked; refusing to overwrite.')
        return
    rng = random.Random(20261118)
    records = []
    for split, per_author in [('train', 12), ('validation', 8), ('test', 8)]:
        source = [json.loads(line) for line in (ROOT / f'data/narrative/{split}.jsonl').read_text(encoding='utf-8').splitlines()]
        for author in sorted({r['author'] for r in source}):
            candidates = [r for r in source if r['author'] == author]
            # Uniform random choice within an author, not choice by desired model answer.
            rng.shuffle(candidates)
            chosen = candidates[:per_author]
            for r in chosen:
                records.append({k: r[k] for k in ['sample_id','doc_id','author','title','year','split','text']})
    rng.shuffle(records)
    for i, r in enumerate(records, 1):
        r['id'] = f's{i:03}'
        r['text_sha256'] = text_hash(r['text'])
    save_json(OUT / 'corpus_private.json', records)
    save_json(OUT / 'schema.json', [r for r in read_json(DATA / 'schema.json') if r['id'] in FEATURES])
    policy = (DATA / 'POLICY.txt').read_text(encoding='utf-8')
    policy += '\nДЛЯ ЭТОГО НАБОРА: размечать только 8 признаков [1,4,5,12,18,19,39,40], не52. Каждый пример — самостоятельный фрагмент; прежние определения и null сохраняются. Формат объекта тот же, features содержит ровно8номеров. Дополнительно поле usable: true/false и quality_note: строка. usable=false только при очевидном редакторском предисловии/литературоведческом комментарии или повреждённом тексте, не из-за сложности/неоднозначности содержания. Не угадывать автора.\n'
    (OUT / 'POLICY.txt').write_text(policy, encoding='utf-8')
    batches = {name: [] for name in 'abc'}
    for i, r in enumerate(records):
        blind = dict(id=r['id'], text=r['text'])
        batches['abc'[i % 3]].append(blind)
        if r['split'] != 'train':
            batches['abc'[(i + 1) % 3]].append(blind)
    for name, batch in batches.items():
        save_json(OUT / f'batch_{name}.json', batch)
    manifest = dict(version=1, date='2026-11-18', feature_ids=FEATURES,
        counts={s: sum(r['split']==s for r in records) for s in ['train','validation','test']},
        author_counts={s:len({r['author'] for r in records if r['split']==s}) for s in ['train','validation','test']},
        batch_counts={k:len(v) for k,v in batches.items()},
        source='Existing literary corpus; old weak labels and model predictions removed before annotation',
        labels='One assistant for train; two for validation/test, disputed values masked. Not human gold.',
        sampling='Uniform random within author, seed20261118; no enrichment using target labels',
        old_model_overlap='Old16-feature models trained on these train-source examples with weak labels; new validation/test remain author-disjoint from that training, but may have been inspected in earlier experiments.',
        selection='Compare frozen MiniLM logistic heads and full fine-tuning, seeds42/43/44; choose family by mean validation macroF1 of labels with both classes; deploy seed42 preassigned. Threshold0.5. Test run once after selection.',
        rare_labels='Features lacking both classes in evaluation are not claimed to be validated; report support/precision/recall.',
        policy_sha256=text_hash(policy))
    save_json(OUT / 'manifest.json', manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
