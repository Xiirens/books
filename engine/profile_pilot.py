"""Feature validation, annotation import and profile comparison."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/profile_pilot_v1'
RESULTS = ROOT / 'results/profile_pilot_v1'
IDS = tuple(i for i in range(1, 54) if i != 28)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def validate_annotation(record, text):
    """Validate evidence spans, feature IDs and label types."""
    if not isinstance(record, dict) or not isinstance(record.get('id'), str):
        raise ValueError('Annotation requires a string id')
    features = record.get('features')
    if not isinstance(features, list) or len(features) != 52:
        raise ValueError(f"{record['id']}: expected exactly 52 features")
    if any(type(f.get('id')) is not int for f in features):
        raise ValueError('Feature ids must be integers')
    if sorted(f['id'] for f in features) != list(IDS):
        raise ValueError(f"{record['id']}: duplicate/missing/unknown feature IDs")
    for f in features:
        value = f.get('value', 'missing')
        if value is not None and (type(value) is not int or value not in (0, 1)):
            raise ValueError(f"{record['id']} f{f['id']}: value must be 0, 1 or null")
        if not isinstance(f.get('reason'), str) or (value != 0 and not f['reason'].strip()):
            raise ValueError(f"{record['id']} f{f['id']}: reason required")
        evidence = f.get('evidence')
        if not isinstance(evidence, str):
            raise ValueError('Evidence must be a string')
        if value == 1 and not evidence.strip():
            raise ValueError(f"{record['id']} f{f['id']}: positive needs evidence")
        if evidence and evidence not in text:
            raise ValueError(f"{record['id']} f{f['id']}: quotation not found: {evidence!r}")
    return sorted(features, key=lambda f: f['id'])


def merge_annotations(texts, batches):
    """Only exact, known agreement becomes a consensus label. Disputes stay unknown."""
    by_id = {r['id']: r for r in texts}
    if len(by_id) != len(texts):
        raise ValueError('Duplicate text IDs')
    records = {key: [] for key in by_id}
    for annotator, batch in batches.items():
        seen = set()
        for record in batch:
            key = record['id']
            if key not in by_id or key in seen:
                raise ValueError(f'Unknown/duplicate text in {annotator}: {key}')
            seen.add(key)
            features = validate_annotation(record, by_id[key]['text'])
            records[key].append((annotator, features))
    merged = []
    for key, annotations in records.items():
        if len(annotations) != 2:
            raise ValueError(f'{key}: exactly two independent annotations required')
        features = []
        for j, feature_id in enumerate(IDS):
            votes = [dict(annotator=name, **fs[j]) for name, fs in annotations]
            values = [v['value'] for v in votes]
            agreed = values[0] is not None and values[0] == values[1]
            features.append(dict(id=feature_id, value=values[0] if agreed else None,
                status='agreement' if agreed else 'uncertain_or_disputed', annotations=votes))
        merged.append(dict(id=key, text=by_id[key]['text'], text_sha256=text_hash(by_id[key]['text']),
            source='two_assistant_annotations_not_human_gold', features=features))
    return merged


def compare_profiles(a, b, feature_ids=IDS):
    fa = {f['id']: f for f in a['features']}
    fb = {f['id']: f for f in b['features']}
    if not set(feature_ids) <= fa.keys() or not set(feature_ids) <= fb.keys():
        raise ValueError('Profile does not contain requested feature IDs')
    known = [k for k in feature_ids if fa[k]['value'] is not None and fb[k]['value'] is not None]
    intersection = sum(min(fa[k]['value'], fb[k]['value']) for k in known)
    union = sum(max(fa[k]['value'], fb[k]['value']) for k in known)
    differences = [k for k in known if fa[k]['value'] != fb[k]['value']]
    return dict(comparable_features=len(known), requested_features=len(feature_ids),
        coverage=len(known) / len(feature_ids) if feature_ids else 0,
        jaccard=intersection / union if union else None,
        hamming_distance=len(differences) / len(known) if known else None,
        positive_intersection=intersection, positive_union=union, different_features=differences,
        unknown_features=[k for k in feature_ids if k not in known],
        same_author_probability=None,
        interpretation='Сходство признаков в доступных координатах; не вероятность общего авторства.')


def prepare_request(text, key, destination):
    if not text.strip():
        raise ValueError('Пустой текст')
    payload = dict(id=key, text=text, text_sha256=text_hash(text),
        schema=read_json(DATA / 'schema.json'), policy=(DATA / 'POLICY.txt').read_text(encoding='utf-8'),
        policy_sha256=text_hash((DATA / 'POLICY.txt').read_text(encoding='utf-8')))
    save_json(destination, payload)
    return payload


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate', action='store_true', help='Validate and merge all three annotation batches')
    args = parser.parse_args()
    if args.validate:
        texts = read_json(DATA / 'texts_blind.json')
        batches = {name: read_json(DATA / f'annotations_{name}.json') for name in 'abc'}
        merged = merge_annotations(texts, batches)
        save_json(RESULTS / 'profiles.json', merged)
        known = sum(f['value'] is not None for r in merged for f in r['features'])
        print(f'Validated: {len(merged)} texts, {known}/{len(merged) * 52} agreed labels')


if __name__ == '__main__':
    main()
