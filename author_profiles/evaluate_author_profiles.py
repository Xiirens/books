"""Fixed descriptive cross-book retrieval from 52-coordinate annotations.

Run only after both annotation passes finish. No learning from query labels.
"""
import argparse, collections, hashlib, itertools, json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances
from profile_annotations import IDS, validate, profile, distance, merge_annotations

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def retrieval(matrix, refs, queries):
    rows = []
    for i, q in enumerate(queries):
        vals = matrix[i]
        valid = [j for j, v in enumerate(vals) if v is not None]
        if len(valid) != len(refs):
            rows.append(dict(book_id=q['book_id'], status='abstain_incomplete_comparison', correct=None))
            continue
        best = min(vals)
        tied = [j for j, v in enumerate(vals) if abs(v - best) < 1e-12]
        target = next((j for j, r in enumerate(refs) if r['author'] == q['author']))
        rank = 1 + sum((v < vals[target] - 1e-12 for v in vals))
        rows.append(dict(book_id=q['book_id'], author=q['author'], status='tie' if len(tied) > 1 else 'ok', nearest_authors=[refs[j]['author'] for j in tied], correct=target in tied and len(tied) == 1, rank=rank, correct_author_distance=vals[target], gap_to_nearest_other=min((v for j, v in enumerate(vals) if j != target)) - vals[target]))
    answered = [r for r in rows if r['correct'] is not None]
    observed = sum((r['correct'] for r in answered))
    result = dict(queries=rows, answered=len(answered), total=len(queries), correct=observed, accuracy=observed / len(answered) if answered else None)
    if len(answered) == len(queries) and len(refs) == len(queries):
        totals = []
        for perm in itertools.permutations(range(len(refs))):
            count = 0
            for i, vals in enumerate(matrix):
                best = min(vals)
                tied = [j for j, v in enumerate(vals) if abs(v - best) < 1e-12]
                count += len(tied) == 1 and tied[0] == perm[i]
            totals.append(count)
        result['exact_permutation_tail_fraction'] = sum((n >= observed for n in totals)) / len(totals)
        result['permutations'] = len(totals)
    return result

def main(study, output):
    protocol = read(study / 'protocol.json')
    blind = read(study / 'texts_blind.json')
    assert hashlib.sha256((study / 'texts_blind.json').read_text(encoding='utf-8').encode('utf-8')).hexdigest() == protocol['blind_sha256']
    texts = {r['id']: r['text'] for r in blind}
    private = read(study / 'private_records.json')
    books = read(study / 'selected_books.json')
    by = collections.defaultdict(list)
    hashes = {}
    for p in sorted((study / 'annotations').glob('*.json')):
        if not p.name.startswith(('first_', 'second_')):
            continue
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        for r in read(p):
            validate(r, texts[r['id']])
            by[r['id']].append((p.name, r))
    assert set(by) == set(texts), 'All 60 inputs must be annotated'
    merged = {}
    first = {}
    disagreements = []
    quality = []
    for key, rr in by.items():
        assert len(rr) == 2, (key, len(rr))
        first_rows = [r for f, r in rr if f.startswith('first_')]
        second_rows = [r for f, r in rr if f.startswith('second_')]
        assert len(first_rows) == len(second_rows) == 1
        a, b = (first_rows[0], second_rows[0])
        first[key] = a
        merged[key] = merge_annotations(a, b)
        for fa, fb in zip(sorted(a['features'], key=lambda f: f['id']), sorted(b['features'], key=lambda f: f['id'])):
            if fa['value'] != fb['value']:
                disagreements.append(dict(id=key, feature_id=fa['id'], first=fa, second=fb))
    for k in IDS:
        pairs = []
        for rr in by.values():
            pairs.append(tuple((next((f['value'] for f in r['features'] if f['id'] == k)) for _, r in rr)))
        known = [(a, b) for a, b in pairs if a is not None and b is not None]
        quality.append(dict(id=k, total=len(pairs), both_known=len(known), agreement_both_known=sum((a == b for a, b in known)) / len(known) if known else None, agreed_positive=sum((a == b == 1 for a, b in pairs)), agreed_negative=sum((a == b == 0 for a, b in pairs)), unknown_or_disagreement=sum((a is None or b is None or a != b for a, b in pairs))))
    refs = [b for b in books if b['role'] == 'reference']
    queries = [b for b in books if b['role'] == 'query']
    outputs = {}
    for label, annotations in [('consensus', merged), ('first_pass_sensitivity', first)]:
        profiles = {b['book_id']: profile([annotations[r['id']] for r in private if r['book_id'] == b['book_id']]) for b in books}
        details = [[distance(profiles[q['book_id']], profiles[r['book_id']]) for r in refs] for q in queries]
        matrix = [[d['distance'] for d in row] for row in details]
        same = [matrix[i][j] for i, q in enumerate(queries) for j, r in enumerate(refs) if q['author'] == r['author'] and matrix[i][j] is not None]
        different = [matrix[i][j] for i, q in enumerate(queries) for j, r in enumerate(refs) if q['author'] != r['author'] and matrix[i][j] is not None]
        outputs[label] = dict(profiles=profiles, distances=details, retrieval=retrieval(matrix, refs, queries), distance_summary=dict(same_author_n=len(same), different_author_n=len(different), same_author_mean=float(np.mean(same)) if same else None, different_author_mean=float(np.mean(different)) if different else None))
    docs = {b['book_id']: '\n'.join((r['text'] for r in private if r['book_id'] == b['book_id'])) for b in books}
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=1, max_features=30000, sublinear_tf=True)
    x = vectorizer.fit_transform([docs[b['book_id']] for b in refs])
    y = vectorizer.transform([docs[b['book_id']] for b in queries])
    lexical = cosine_distances(y, x).tolist()
    lengths = {b['book_id']: float(np.mean([r['word_count'] for r in private if r['book_id'] == b['book_id']])) for b in books}
    length_distances = [[abs(lengths[q['book_id']] - lengths[r['book_id']]) for r in refs] for q in queries]
    report = dict(protocol=protocol, reference_books=refs, query_books=queries, annotation_hashes=hashes, annotation_quality=quality, methods=outputs, lexical_baseline=dict(description='char TF-IDF 3–5; vocabulary/IDF on reference books only; cosine distance', distances=lexical, retrieval=retrieval(lexical, refs, queries)), length_control=dict(description='Absolute difference of mean excerpt word counts; diagnostic only', mean_words=lengths, distances=length_distances, retrieval=retrieval(length_distances, refs, queries)), interpretation='Closed-set retrieval among three authors, not BA or calibrated authorship probability. Same-series and annotation confounds remain. Second assistant pass is blinded to first outputs, not statistically independent human validation.')
    save(output / 'results.json', report)
    save(output / 'consensus_annotations.json', list(merged.values()))
    save(output / 'disagreements.json', disagreements)
    print(json.dumps({k: v['retrieval'] for k, v in outputs.items()}, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    main(args.study, args.output)
