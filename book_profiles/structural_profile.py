"""Transparent stylometric measurements; these are not the semantic 52 labels.

Morphology uses pymorphy3's highest-scoring context-free parse. Ambiguity is
measured, not hidden. Frequencies describe the supplied text, not personality.
"""

from functools import lru_cache
import re
import numpy as np
from razdel import sentenize
import pymorphy3

WORD = re.compile("[а-яёa-z]+(?:[-’'][а-яёa-z]+)*", re.I)
FUNCTION_WORDS = tuple(
    "и а но или либо да зато однако что чтобы если когда пока хотя потому поэтому как будто словно чем так тоже также же ли бы ведь даже только уже еще ещё не ни нет без в во на за из от до по под над при про с со у к ко о об для между через он она оно они я мы ты вы это тот этот весь свой мой его ее её их который какой кто никто ничего себя".split()
)
POS = (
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
    "NPRO",
    "PRED",
    "PREP",
    "CONJ",
    "PRCL",
    "INTJ",
)
PUNCTUATION = {
    "comma": ",",
    "semicolon": ";",
    "colon": ":",
    "question": "?",
    "exclamation": "!",
    "ellipsis": "…",
    "bracket_open": "(",
}
_MORPH = None


@lru_cache(maxsize=200000)
def parse(token):
    global _MORPH
    if _MORPH is None:
        _MORPH = pymorphy3.MorphAnalyzer()
    alternatives = _MORPH.parse(token)
    p = alternatives[0]
    return dict(
        pos=p.tag.POS,
        tense=p.tag.tense,
        person=p.tag.person,
        number=p.tag.number,
        normal=p.normal_form,
        ambiguous=len({str(a.tag) for a in alternatives if a.score >= 0.1}) > 1,
    )


def sample_windows(text, budget=1000, window_words=250):
    """Exact nonoverlapping word windows with reproducible character offsets."""
    words = list(WORD.finditer(text))
    if budget <= 0 or budget % window_words:
        raise ValueError("Budget must be a positive multiple of window_words")
    if len(words) < budget:
        raise ValueError(f"Need {budget} words; found {len(words)}")
    n = budget // window_words
    result = []
    for i in range(n):
        lo = i * len(words) // n
        hi = (i + 1) * len(words) // n
        begin = lo + (hi - lo - window_words) // 2
        end = begin + window_words
        a, b = (words[begin].start(), words[end - 1].end())
        result.append(
            dict(text=text[a:b], start=a, end=b, word_start=begin, word_end=end, words=window_words)
        )
    assert all((a["end"] <= b["start"] for a, b in zip(result, result[1:])))
    return result


def extract(blocks, morphology=True):
    """Compute pooled proportions, returning measurements and text support."""
    if isinstance(blocks, str):
        blocks = [dict(text=blocks)]
    texts = [b["text"] for b in blocks]
    tokens = [m.group().lower() for t in texts for m in WORD.finditer(t)]
    if not tokens:
        raise ValueError("No word tokens in input")
    n = len(tokens)
    lengths = np.asarray([len(t) for t in tokens], dtype=float)
    features = {
        "word_length_mean": float(lengths.mean()),
        "word_length_std": float(lengths.std()),
        "word_length_short_fraction": float((lengths <= 3).mean()),
        "word_length_long_fraction": float((lengths >= 9).mean()),
    }
    sentence_lengths, paragraph_lengths = ([], [])
    dialogue_lines = total_lines = 0
    for text in texts:
        sentences = list(sentenize(text))
        sentence_lengths.extend((len(WORD.findall(s.text)) for s in sentences[1:-1]))
        lines = [line for line in text.splitlines() if WORD.search(line)]
        for line in lines[1:-1]:
            paragraph_lengths.append(len(WORD.findall(line)))
            total_lines += 1
            dialogue_lines += bool(re.match("^\\s*[-—–]", line))
    for prefix, vals in [("sentence", sentence_lengths), ("paragraph", paragraph_lengths)]:
        a = np.asarray(vals, dtype=float)
        for label, value in [
            ("mean", np.mean(a) if len(a) else None),
            ("median", np.median(a) if len(a) else None),
            ("std", np.std(a) if len(a) else None),
        ]:
            features[f"{prefix}_words_{label}"] = None if value is None else float(value)
    features["dialogue_paragraph_fraction"] = dialogue_lines / total_lines if total_lines else None
    joined = "\n".join(texts)
    for name, char in PUNCTUATION.items():
        features[f"punct_{name}_per_word"] = joined.count(char) / n
    features["punct_ellipsis_per_word"] = len(re.findall("\\.{3,}|…", joined)) / n
    features["punct_dash_per_word"] = len(re.findall("—|–|--+", joined)) / n
    features["quote_per_word"] = sum((joined.count(c) for c in '«»“”"')) / n
    counts = {t: 0 for t in FUNCTION_WORDS}
    for token in tokens:
        if token in counts:
            counts[token] += 1
    for token, count in counts.items():
        features["function_" + token] = count / n
    features["type_token_ratio"] = len(set(tokens)) / n
    if morphology:
        parsed = [parse(token) for token in tokens]
        for pos in POS:
            features["pos_" + pos] = sum((p["pos"] == pos for p in parsed)) / n
        verbs = [p for p in parsed if p["pos"] == "VERB"]
        for tense in ("past", "pres", "futr"):
            features["finite_verb_" + tense + "_fraction"] = (
                sum((p["tense"] == tense for p in verbs)) / len(verbs) if verbs else None
            )
        features["morph_ambiguous_fraction"] = sum((p["ambiguous"] for p in parsed)) / n
        features["morph_unknown_pos_fraction"] = sum((p["pos"] is None for p in parsed)) / n
    return dict(
        features=features,
        support=dict(
            words=n,
            blocks=len(blocks),
            complete_inner_sentences=len(sentence_lengths),
            complete_inner_paragraphs=total_lines,
        ),
        method="structural_v1",
        caveats=[
            "context-free morphological parse",
            "dialogue marker is an orthographic proxy, not semantic speech attribution",
            "punctuation may depend on editor and edition",
            "boundary sentences excluded from length estimates",
        ],
    )
