"""Lexical and topic-reduced controls without artificial inter-window n-grams."""

import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances
from .structural_profile import WORD, parse

CONTENT_POS = {
    "NOUN",
    "ADJF",
    "ADJS",
    "COMP",
    "VERB",
    "INFN",
    "PRTF",
    "PRTS",
    "GRND",
    "NUMR",
    "ADVB",
}


def char_ngrams(blocks):
    if isinstance(blocks, str):
        blocks = [blocks]
    grams = []
    for block in blocks:
        text = re.sub("\\s\\s+", " ", block.lower())
        for n in (3, 4, 5):
            grams.extend((text[i : i + n] for i in range(max(0, len(text) - n + 1))))
    return grams


def masked_block(text):
    """Replace content words with POS tags; retain function words and punctuation.

    This is a topic-reduction control, not proof of content independence. The
    morphological parser is context-free and may make mistakes.
    """
    parts = []
    end = 0
    for m in WORD.finditer(text):
        parts.append(text[end : m.start()])
        token = m.group().lower()
        pos = parse(token)["pos"]
        parts.append("<" + pos + ">" if pos in CONTENT_POS else token)
        end = m.end()
    parts.append(text[end:])
    return "".join(parts)


def transform_blocks(blocks, mask=False):
    return [masked_block(b) for b in blocks] if mask else list(blocks)


def vectorizer():
    return TfidfVectorizer(analyzer=char_ngrams, max_features=30000, min_df=1, sublinear_tf=True)


def distances(reference, query, mask=False):
    refs = [transform_blocks(b, mask) for b in reference]
    qs = [transform_blocks(b, mask) for b in query]
    v = vectorizer()
    x = v.fit_transform(refs)
    return (cosine_distances(v.transform(qs), x), v)
