"""A fixed character-frequency representation with no fitted vocabulary or IDF."""

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.feature_extraction import FeatureHasher
from sklearn.preprocessing import normalize
from .window_lexical import char_ngrams, transform_blocks

HASHING_CONFIG = dict(n_features=2**20, alternate_sign=False, idf=False, ngrams=[3, 4, 5])


def encode(blocks, masked=False, log_tf=True):
    """Encode documents represented as lists of nonoverlapping text windows.

    N-grams never cross window boundaries. Hash collisions remain possible;
    the representation must be evaluated with this fixed dimensionality.
    """
    vectorizer = HashingVectorizer(
        analyzer=char_ngrams,
        n_features=HASHING_CONFIG["n_features"],
        alternate_sign=False,
        norm=None,
    )
    matrix = vectorizer.transform([transform_blocks(book, masked) for book in blocks])
    if log_tf:
        matrix.data = 1 + np.log(matrix.data)
    return normalize(matrix)


def explain_pair(blocks, top_n=10):
    """Exact hash contributions; unit-vector cosine distance is half squared L2.

    Buckets can contain several strings. Their contributions explain the
    representation, not a unique author or a causal interpretation of style.
    """
    if len(blocks) != 2:
        raise ValueError("Two documents required")
    matrix = encode(blocks)
    values = [dict(zip(row.indices, row.data)) for row in [matrix.getrow(0), matrix.getrow(1)]]
    buckets = []
    for book in blocks:
        strings = sorted(set(char_ngrams(book)))
        hashes = FeatureHasher(
            n_features=HASHING_CONFIG["n_features"], input_type="string", alternate_sign=False
        ).transform([[g] for g in strings])
        mapping = {}
        for i, gram in enumerate(strings):
            indices = hashes.getrow(i).indices
            assert len(indices) == 1
            mapping.setdefault(int(indices[0]), []).append(gram)
        buckets.append(mapping)
    all_ids = set(values[0]) | set(values[1])
    rows = []
    for index in all_ids:
        a, b = (values[0].get(index, 0.0), values[1].get(index, 0.0))
        ga, gb = (buckets[0].get(index, []), buckets[1].get(index, []))
        rows.append(
            dict(
                bucket=int(index),
                grams_a=ga,
                grams_b=gb,
                weight_a=float(a),
                weight_b=float(b),
                similarity_contribution=float(a * b),
                distance_contribution=float(0.5 * (a - b) ** 2),
                collision_ambiguous=len(set(ga + gb)) > 1,
                shared_actual_grams=sorted(set(ga) & set(gb)),
            )
        )
    distance = sum((r["distance_contribution"] for r in rows))
    similarity = sum((r["similarity_contribution"] for r in rows))
    if matrix.getrow(0).nnz and matrix.getrow(1).nnz:
        assert abs(distance - (1 - similarity)) < 1e-08
    else:
        raise ValueError("Nonempty representations required")
    return dict(
        distance=distance,
        similarity=similarity,
        largest_distance_terms=sorted(
            rows, key=lambda r: (-r["distance_contribution"], r["bucket"])
        )[:top_n],
        largest_shared_terms=sorted(
            [r for r in rows if r["similarity_contribution"] > 0],
            key=lambda r: (-r["similarity_contribution"], r["bucket"]),
        )[:top_n],
        interpretation="Exact contributions of hashed character frequencies, not evidence of unique authorship; collisions are explicitly marked.",
    )
