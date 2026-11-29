"""Validated 52-label annotations and fixed descriptive cross-book distances."""
import hashlib, json, math
from pathlib import Path
IDS = tuple((i for i in range(1, 54) if i != 28))

def validate(record, text):
    if not isinstance(record.get('id'), str):
        raise ValueError('Missing record id')
    if record.get('text_sha256') != hashlib.sha256(text.encode('utf-8')).hexdigest():
        raise ValueError('Text version mismatch')
    if not all((isinstance(record.get(k), str) and record[k].strip() for k in ('annotator', 'schema_version'))):
        raise ValueError('Missing provenance')
    features = record.get('features', [])
    if len(features) != 52 or any((type(f.get('id')) is not int for f in features)) or sorted((f['id'] for f in features)) != list(IDS):
        raise ValueError('Expected all 52 unique source ids')
    for f in features:
        if 'value' not in f:
            raise ValueError('Explicit value is required; missing is not unknown')
        v = f.get('value')
        if v is not None and (type(v) is not int or v not in (0, 1)):
            raise ValueError('Expected 0, 1 or null')
        evidence = f.get('evidence', [])
        if not isinstance(evidence, list):
            raise ValueError('Evidence must be a list of exact spans')
        for e in evidence:
            if not isinstance(e, str) or not e or e not in text:
                raise ValueError('Evidence not found verbatim')
        reason = f.get('reason', '')
        if not isinstance(reason, str):
            raise ValueError('Reason must be text')
        if v == 1 and (not evidence or not reason.strip()):
            raise ValueError('Positive label needs textual evidence and a reason')
        if v is None and (not reason.strip()):
            raise ValueError('Unknown label needs a reason')
    return record

def profile(records):
    if not records:
        raise ValueError('Empty book profile')
    out = {}
    for k in IDS:
        values = [next((f['value'] for f in r['features'] if f['id'] == k)) for r in records]
        known = [v for v in values if v is not None]
        out[k] = dict(positive=sum(known), negative=len(known) - sum(known), known=len(known), unknown=len(values) - len(known), frequency=sum(known) / len(known) if known else None)
    return out

def distance(a, b, min_known=6, min_dimensions=26):
    keys = [k for k in IDS if a[k]['known'] >= min_known and b[k]['known'] >= min_known]
    values = [abs(a[k]['frequency'] - b[k]['frequency']) for k in keys]
    return dict(distance=sum(values) / len(values) if len(keys) >= min_dimensions else None, comparable_features=len(keys), feature_ids=keys, status='ok' if len(keys) >= min_dimensions else 'insufficient_coverage')

def merge_annotations(first, second):
    """Merge matching labels; retain disagreements as unknown."""
    if first['id'] != second['id'] or first['text_sha256'] != second['text_sha256']:
        raise ValueError('Different inputs')
    if first['schema_version'] != second['schema_version']:
        raise ValueError('Different annotation policies')
    if first['annotator'] == second['annotator']:
        raise ValueError('Same annotator; cannot claim two-rater agreement')
    aa = {f['id']: f for f in first['features']}
    bb = {f['id']: f for f in second['features']}
    result = []
    for k in IDS:
        a, b = (aa[k], bb[k])
        agreed = a['value'] is not None and a['value'] == b['value']
        result.append(dict(id=k, value=a['value'] if agreed else None, evidence=list(dict.fromkeys(a['evidence'] + b['evidence'])) if agreed else [], reason='agreement' if agreed else 'unknown_or_disagreement', raw_values=[a['value'], b['value']]))
    return dict(id=first['id'], text_sha256=first['text_sha256'], annotator='consensus:' + first['annotator'] + '+' + second['annotator'], schema_version=first['schema_version'], features=result)
