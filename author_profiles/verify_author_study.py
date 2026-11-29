"""Recheck the frozen study and reproduce saved numerical results."""
import argparse, contextlib, hashlib, io, json, tempfile
from collections import Counter
from pathlib import Path
from evaluate_author_profiles import main as evaluate
from profile_annotations import IDS, validate

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def main(study, results, corpus):
    protocol = read(study / 'protocol.json')
    private = read(study / 'private_records.json')
    blind = read(study / 'texts_blind.json')
    books = read(study / 'selected_books.json')
    assert len(blind) == len(private) == 60
    assert hashlib.sha256((study / 'texts_blind.json').read_text(encoding='utf-8').encode('utf-8')).hexdigest() == protocol['blind_sha256']
    assert sorted((x['id'] for x in read(study / 'schema.json'))) == list(IDS)
    assert len({r['id'] for r in blind}) == len({r['text_sha256'] for r in blind}) == 60
    assert len(books) == 6 and len({b['author'] for b in books}) == 3
    for author in {b['author'] for b in books}:
        assert sorted((b['role'] for b in books if b['author'] == author)) == ['query', 'reference']
    for book in books:
        rows = sorted((r for r in private if r['book_id'] == book['book_id']), key=lambda r: r['paragraph_start'])
        assert len(rows) == 10
        assert all((a['paragraph_end_exclusive'] <= b['paragraph_start'] for a, b in zip(rows, rows[1:])))
        text = (corpus / 'cleaned' / f"{book['book_id']}.txt").read_text(encoding='utf-8')
        for r in rows:
            assert r['text'] in text
            assert r['text_sha256'] == hashlib.sha256(r['text'].encode()).hexdigest()
            assert r['author'] == book['author'] and r['role'] == book['role']
    inputs = {r['id']: r['text'] for r in blind}
    counts = Counter()
    raters = {k: set() for k in inputs}
    files = sorted((p for p in (study / 'annotations').glob('*.json') if p.name.startswith(('first_', 'second_'))))
    assert len(files) == 6
    for p in files:
        rows = read(p)
        assert len(rows) == 20 and len({r['id'] for r in rows}) == 20
        for r in rows:
            validate(r, inputs[r['id']])
            assert r['schema_version'] == 'author_books_schema_v2'
            counts[r['id']] += 1
            raters[r['id']].add(r['annotator'])
    assert set(counts) == set(inputs) and all((n == 2 for n in counts.values())) and all((len(v) == 2 for v in raters.values()))
    with tempfile.TemporaryDirectory() as temp:
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate(study, Path(temp))
        assert read(Path(temp) / 'results.json') == read(results / 'results.json')
        assert read(Path(temp) / 'consensus_annotations.json') == read(results / 'consensus_annotations.json')
    report = {'inputs': 60, 'books': 6, 'authors': 3, 'annotations': 120, 'label_slots': 6240, 'all_52_ids_present': True, 'positive_evidence_exact': True, 'policy_version_consistent': True, 'all_excerpts_unchanged_after_cleanup': True, 'within_book_excerpts_nonoverlapping': True, 'reference_and_query_books_disjoint': True, 'two_different_worker_roles_per_fragment': True, 'numerical_results_reproduced': True, 'not_verified_by_this_check': ['semantic correctness of labels', 'human annotation agreement', 'generalization to other authors, series, genres or periods'], 'status': 'technical checks passed'}
    (results / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--corpus', type=Path, required=True)
    a = p.parse_args()
    main(a.study, a.results, a.corpus)
