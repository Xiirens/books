"""Inference for the development-stage authorship ensemble."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from author_style_v2 import ROOT, read, sha
from compare_author_v7 import predict as base_predict

TEXT_A = ''
TEXT_B = ''
MODEL = ROOT / 'results/author_blends_v20'


def predict(a, b):
    meta = read(MODEL / 'deployment.json')
    base_dir = ROOT / 'results/author_cv_v7_symmetric'
    for path, key in [(MODEL / 'prototype.joblib', 'prototype_sha256'),
                      (base_dir / 'model.joblib', 'base_model_sha256'),
                      (base_dir / 'vectorizers.joblib', 'base_vectorizers_sha256')]:
        if sha(path) != meta[key]:
            raise ValueError('Контрольная сумма не совпала: ' + str(path))
    base = base_predict(a, b)
    bundle = joblib.load(MODEL / 'prototype.joblib')
    x = normalize(sparse.hstack([bundle['vectorizers'][k].transform([a, b])
                                for k in ['char', 'word']], format='csr'))
    z = bundle['projector'].predict(x)
    z = normalize(z - z.mean(axis=1, keepdims=True))
    prototype = float((np.dot(z[0], z[1]) + 1) / 2)
    score = meta['weights']['base'] * base['score'] + meta['weights']['prototype'] * prototype
    return dict(words=base['words'], score=score, threshold=meta['threshold'],
                decision=bool(score >= meta['threshold']) if base['supported_length'] else None,
                supported_length=base['supported_length'],
                components=dict(base=base['score'], prototype=prototype),
                independent_evaluation=None,
                scope='Литературная русская проза. Оценка сходства, не вероятность общего авторства. '
                      'Эта комбинация пока проверена только при разработке; BA=0,639.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['a', 'b', 'a-file', 'b-file', 'json-out']:
        p.add_argument('--' + key)
    p.add_argument('--example', action='store_true')
    args = p.parse_args()
    a = Path(args.a_file).read_text(encoding='utf-8-sig') if args.a_file else args.a or TEXT_A
    b = Path(args.b_file).read_text(encoding='utf-8-sig') if args.b_file else args.b or TEXT_B
    if args.example:
        rows = read(ROOT / 'data/author_length_v1/records.json')
        pair = next(x for x in read(ROOT / 'data/author_cv_v7_symmetric/pairs.json')
                    if x['condition'] == '500/500')
        a, b = rows[pair['a']]['text'], rows[pair['b']]['text']
        print('Пример из материала разработки, не новый тест качества.')
    if not a or not b:
        p.error('Укажите TEXT_A/TEXT_B, --a-file и --b-file или --example.')
    r = predict(a, b)
    print('Слов в текстах:', *r['words'])
    print(f"Оценка модели: {r['score']:.3f}; порог: {r['threshold']:.3f}.")
    if r['decision'] is None:
        print('Длина вне рабочего диапазона 100–600 слов: бинарный вывод не показан.')
    else:
        print('Вывод модели:', 'один автор' if r['decision'] else 'разные авторы')
    print(r['scope'])
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
