"""Development-fitted distances and book-level evaluation utilities."""
import itertools
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_distances

def feature_group(name):
    if name.startswith('function_'): return 'function_words'
    if name.startswith(('pos_', 'finite_verb_')): return 'morphology'
    if name.startswith(('morph_ambiguous', 'morph_unknown')): return 'diagnostic'
    if name.startswith(('punct_', 'quote_')): return 'punctuation'
    return 'lengths_dialogue_diversity'

def fit_scaler(rows):
    """Missing values stay missing; constant dev coordinates are not scored."""
    keys = sorted(set.intersection(*(set(r) for r in rows)))
    scaler = {}
    for key in keys:
        if feature_group(key) == 'diagnostic': continue
        vals = np.asarray([r[key] for r in rows if r[key] is not None], dtype=float)
        if len(vals) < max(3, .8*len(rows)): continue
        scale = float(np.quantile(vals,.75)-np.quantile(vals,.25))
        if scale < 1e-9: scale = float(vals.std())
        if scale < 1e-9: continue
        scaler[key] = dict(center=float(np.median(vals)), scale=scale, group=feature_group(key))
    return scaler

def structural_distance(a, b, scaler, group=None):
    blocks = {}
    for k, s in scaler.items():
        if group and s['group'] != group: continue
        if a.get(k) is None or b.get(k) is None: continue
        value = min(abs(a[k]-b[k])/s['scale'], 4.)/4.
        blocks.setdefault(s['group'], []).append(value)
    if not blocks: return None
    return float(np.mean([np.mean(v) for v in blocks.values()]))

def lexical_matrix(reference, query):
    v = TfidfVectorizer(analyzer='char', ngram_range=(3,5), max_features=30000, min_df=1, sublinear_tf=True)
    a = v.fit_transform(reference)
    return cosine_distances(v.transform(query), a)

def retrieval(matrix, queries, references):
    rows = []
    for q, dist in zip(queries, matrix):
        known = [(float(v), r) for v,r in zip(dist,references) if v is not None and np.isfinite(v)]
        own = [v for v,r in known if r['author'] == q['author']]
        if not known or not own:
            rows.append(dict(book_id=q['book_id'], author=q['author'], status='abstain', correct=False)); continue
        best = min(v for v,r in known)
        nearest = sorted({r['author'] for v,r in known if abs(v-best)<1e-12})
        rank = 1+len({r['author'] for v,r in known if v<min(own)-1e-12})
        rows.append(dict(book_id=q['book_id'], author=q['author'], status='ok' if len(nearest)==1 else 'tie', nearest_authors=nearest, rank=rank, correct=nearest==[q['author']]))
    return dict(total=len(rows), answered=sum(r['status']!='abstain' for r in rows), correct=sum(r['correct'] for r in rows), queries=rows)

def pair_metrics(pairs, threshold=None):
    usable = [p for p in pairs if p['distance'] is not None]
    y = np.asarray([p['same_author'] for p in usable], dtype=int)
    d = np.asarray([p['distance'] for p in usable], dtype=float)
    if len(set(y))<2: return dict(status='both_classes_required', pairs=len(usable))
    if threshold is None:
        options = np.r_[-1e-9, np.unique(d), float(d.max())+1e-9]
        threshold = float(max(options,key=lambda t:(balanced_accuracy_score(y,d<=t),-t)))
    return dict(pairs=len(usable), positive=int(y.sum()), negative=int((1-y).sum()), threshold=threshold, balanced_accuracy=float(balanced_accuracy_score(y,d<=threshold)), roc_auc=float(roc_auc_score(y,-d)), same_mean=float(d[y==1].mean()), different_mean=float(d[y==0].mean()))

def all_pairs(docs, features, scaler):
    return [dict(a=a['book_id'], b=b['book_id'], author_a=a['author'], author_b=b['author'], same_author=a['author']==b['author'], distance=structural_distance(features[a['book_id']],features[b['book_id']],scaler)) for a,b in itertools.combinations(docs,2)]
