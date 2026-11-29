"""Compare stored book profiles."""
import argparse, json
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--query', help='Book id, as listed without this argument')
    p.add_argument('--details', action='store_true')
    a = p.parse_args()
    r = json.loads(a.results.read_text(encoding='utf-8'))
    if not a.query:
        print('Проверочные книги:')
        for b in r['query_books']:
            print(b['book_id'], b['author'], '—', b['title'])
        return
    ix = next((i for i, b in enumerate(r['query_books']) if b['book_id'] == a.query), None)
    if ix is None:
        p.error('Unknown query book id')
    q = r['query_books'][ix]
    model = r['methods']['consensus']
    print(q['author'], '—', q['title'])
    print('Профиль по согласованной разметке, не вывод новой нейросети.')
    for ref, d in zip(r['reference_books'], model['distances'][ix]):
        print(ref['author'], ':', f"расстояние {d['distance']:.3f}" if d['distance'] is not None else 'недостаточно покрытия', f"({d['comparable_features']} координат)")
        if a.details and d['distance'] is not None:
            x = model['profiles'][ref['book_id']]
            y = model['profiles'][q['book_id']]
            diffs = sorted([(k, abs(x[str(k)]['frequency'] - y[str(k)]['frequency'])) for k in d['feature_ids']], key=lambda t: t[1], reverse=True)[:5]
            print('Наибольшие различия по ID:', ', '.join((f'{k}: {v:.2f}' for k, v in diffs)))
    result = model['retrieval']['queries'][ix]
    print('Ближайшие профили:', ', '.join(result.get('nearest_authors', [])) or 'нет оценки')
    print('Это сравнение трёх авторов внутри литературных циклов; расстояние не является вероятностью авторства.')
if __name__ == '__main__':
    main()
