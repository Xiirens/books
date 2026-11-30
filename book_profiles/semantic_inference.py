"""Local-feature inference with visible sampling, coverage and verbatim examples."""

import json
import hashlib
from bisect import bisect_right
from pathlib import Path
import numpy as np
import torch
from razdel import sentenize
from transformers import AutoTokenizer
from .feature_schema import FEATURE_IDS
from .text_encoding import encode_example
from .semantic_model import Student, predict
from .structural_profile import sample_windows, WORD
from .profile_aggregation import inverse_positive_weight


def full_sentence_windows(text, sentences, max_words=250):
    """Cover every sentence once, using local contexts with intact boundaries."""
    windows = []
    current = []
    words = 0

    def flush():
        if current:
            a, b = (current[0].start, current[-1].stop)
            windows.append(dict(text=text[a:b], start=a, end=b, words=words))

    for sentence in sentences:
        count = len(WORD.findall(sentence.text))
        if current and words + count > max_words:
            flush()
            current = []
            words = 0
        current.append(sentence)
        words += count
    flush()
    return windows


class SemanticPredictor:

    def __init__(self, model_dir, device=None):
        model_dir = Path(model_dir)
        self.config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if self.config.get("feature_ids") != FEATURE_IDS:
            raise ValueError("Checkpoint feature order differs from the supported schema")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir / "tokenizer", local_files_only=True
        )
        self.model = Student(model_dir / "encoder", False, self.config.get("pooling", "all"))
        self.model.head.load_state_dict(
            torch.load(model_dir / "head.pt", map_location="cpu", weights_only=True)
        )
        self.model.to(self.device).eval()
        self.training = json.loads(
            (model_dir / "training_summary.json").read_text(encoding="utf-8")
        )
        self.active = {r["id"]: r["active"] for r in self.training["eligible"]}
        if set(self.active) != set(FEATURE_IDS):
            raise ValueError("Checkpoint support metadata is incomplete")
        self.positive_weights = {
            r["id"]: float(np.clip(r["negative"] / max(r["positive"], 1), 0.1, 10))
            for r in self.training["eligible"]
        }
        files = [
            model_dir / "config.json",
            model_dir / "head.pt",
            model_dir / "training_summary.json",
            model_dir / "encoder/config.json",
        ]
        files.extend(sorted((p for p in (model_dir / "tokenizer").iterdir() if p.is_file())))
        files.extend(sorted((model_dir / "encoder").glob("*.safetensors")))
        self.provenance = {}
        for path in files:
            with path.open("rb") as stream:
                self.provenance[path.relative_to(model_dir).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()

    def sentences(self, rows):
        enc = []
        kept = []
        audit = []
        for r in rows:
            e, a = encode_example(r, self.tokenizer, self.config["max_length"])
            audit.append(a)
            if e is not None:
                enc.append(e)
                kept.append(r)
        scores = (
            predict(self.model, enc, self.tokenizer, self.device, 8)
            if enc
            else np.empty((0, len(FEATURE_IDS)))
        )
        for j, k in enumerate(FEATURE_IDS):
            if not self.active[k]:
                scores[:, j] = np.nan
        return (kept, scores, audit)

    def book(self, text, budget=1000):
        if not WORD.search(text):
            raise ValueError("Text contains no word tokens")
        sentences = list(sentenize(text))
        windows = (
            sample_windows(text, budget)
            if budget is not None
            else full_sentence_windows(text, sentences)
        )
        stops = [s.stop for s in sentences]
        rows = []
        edges = 0
        for wi, w in enumerate(windows):
            first = bisect_right(stops, w["start"])
            for si in range(first, len(sentences)):
                s = sentences[si]
                if s.start >= w["end"]:
                    break
                if s.stop <= w["start"]:
                    continue
                if s.start < w["start"] or s.stop > w["end"]:
                    edges += 1
                    continue
                rows.append(
                    dict(
                        id=f"w{wi}_s{si}",
                        window=wi,
                        text=s.text,
                        context=w["text"],
                        start=s.start - w["start"],
                        end=s.stop - w["start"],
                        original_start=s.start,
                        original_end=s.stop,
                    )
                )
        kept, scores, audit = self.sentences(rows)
        features = []
        for j, k in enumerate(FEATURE_IDS):
            good = np.isfinite(scores[:, j])
            v = scores[good, j]
            examples = []
            for i in sorted(np.flatnonzero(good), key=lambda i: -scores[i, j]):
                if scores[i, j] < 0.5 or len(examples) >= 3:
                    break
                r = kept[i]
                w = windows[r["window"]]
                examples.append(
                    dict(
                        text=r["text"],
                        score=float(scores[i, j]),
                        start=r["original_start"],
                        end=r["original_end"],
                        window=r["window"],
                        context=w["text"],
                        context_start=w["start"],
                        context_end=w["end"],
                        context_note="Source window for reading the quote; model context may be shorter due to token budget",
                    )
                )
            by_window = []
            for wi in range(len(windows)):
                ii = [
                    i for i, r in enumerate(kept) if r["window"] == wi and np.isfinite(scores[i, j])
                ]
                by_window.append(
                    dict(
                        window=wi,
                        evaluated_sentences=len(ii),
                        positive_sentences=int(np.sum(scores[ii, j] >= 0.5)),
                        positive_fraction=float(np.mean(scores[ii, j] >= 0.5)) if ii else None,
                    )
                )
            features.append(
                dict(
                    id=k,
                    status="model_estimate" if len(v) else "unsupported",
                    measurement_unit="sentence",
                    evaluated_sentences=len(v),
                    positive_sentences=int(np.sum(v >= 0.5)),
                    positive_fraction=float(np.mean(v >= 0.5)) if len(v) else None,
                    mean_score=float(np.mean(v)) if len(v) else None,
                    inverse_weight_mean_score=(
                        float(np.mean(inverse_positive_weight(v, self.positive_weights[k])))
                        if len(v)
                        else None
                    ),
                    positive_loss_weight=self.positive_weights[k],
                    examples=examples,
                    windows=by_window,
                )
            )
        return dict(
            features=features,
            complete_sentences=len(rows),
            encoded_sentences=len(kept),
            excluded_boundary_segments=edges,
            tokenization=audit,
            model=dict(
                pooling=self.config.get("pooling", "all"),
                feature_ids=FEATURE_IDS,
                files_sha256=self.provenance,
            ),
            coverage_mode=(
                "fixed word sample" if budget is not None else "all sentences with local contexts"
            ),
            sampled_words=sum((w["words"] for w in windows)),
            threshold=0.5,
            unit="fraction of complete sampled sentences classified positive",
            score_interpretation="class-weighted classifier score, not calibrated probability or intensity",
            inverse_weight_interpretation="algebraic correction for positive loss weight; empirically assessed aggregation, not guaranteed calibration",
            evidence_interpretation="verbatim sentences selected by model score; a reader must check the proposed feature",
            windows=[
                dict(index=i, start=w["start"], end=w["end"], words=w.get("words"))
                for i, w in enumerate(windows)
            ],
        )
