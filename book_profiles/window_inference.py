"""Classify fixed-size text windows."""

import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from .window_encoding import encode_windows
from .structural_profile import sample_windows, WORD
from .window_heads import IDS, predict
from .model_fingerprint import encoder_fingerprint


class WindowPredictor:

    def __init__(self, model_dir, device=None, encoder_dir=None):
        root = Path(model_dir)
        self.summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        if self.summary.get("feature_ids") != IDS:
            raise ValueError("Expected a full window model with the fixed 52-feature registry")
        self.heads = joblib.load(root / "heads.joblib")
        if len(self.heads) != len(IDS):
            raise ValueError("Head count mismatch")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        encoder = encoder_dir or self.summary["encoder"]
        self.encoder_provenance = encoder_fingerprint(encoder)
        expected = self.summary.get("encoder_files_sha256")
        if expected is not None and self.encoder_provenance != expected:
            raise ValueError("Window encoder differs from the fitted classifier encoder")
        self.encoder_verified = expected is not None
        self.tokenizer = AutoTokenizer.from_pretrained(
            encoder, local_files_only=True, fix_mistral_regex=False
        )
        self.encoder = (
            AutoModel.from_pretrained(encoder, local_files_only=True).to(self.device).eval()
        )
        self.provenance = {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ["heads.joblib", "summary.json"]
        }

    def windows(self, windows):
        vectors = []
        coverage = []
        for w in windows:
            vector, stats = encode_windows(
                [w["text"]], self.tokenizer, self.encoder, 512, self.device
            )
            vectors.append(vector)
            coverage.append(stats)
        if not vectors:
            return (np.empty((0, len(IDS))), coverage)
        return (predict(self.heads, np.asarray(vectors)), coverage)

    def book(self, text, budget=1000):
        words = list(WORD.finditer(text))
        if budget is None:
            windows = [
                dict(
                    start=words[i].start(),
                    end=words[i + 249].end(),
                    text=text[words[i].start() : words[i + 249].end()],
                )
                for i in range(0, len(words) - 249, 250)
            ]
        else:
            windows = sample_windows(text, budget)
        scores, coverage = self.windows(windows)
        features = []
        for j, k in enumerate(IDS):
            values = scores[:, j]
            valid = np.isfinite(values)
            positive = valid & (values >= 0.5)
            examples = []
            for i in sorted(np.flatnonzero(positive), key=lambda i: -values[i])[:3]:
                w = windows[i]
                examples.append(
                    dict(
                        text=w["text"],
                        start=w["start"],
                        end=w["end"],
                        score=float(values[i]),
                        meaning="Whole window classified positive; no localized evidence extractor",
                    )
                )
            features.append(
                dict(
                    id=k,
                    status="model_estimate" if valid.any() else "unsupported",
                    measurement_unit="250-word window",
                    evaluated_windows=int(valid.sum()),
                    positive_windows=int(positive.sum()),
                    positive_fraction=float(positive.sum() / valid.sum()) if valid.any() else None,
                    mean_score=float(np.mean(values[valid])) if valid.any() else None,
                    examples=examples,
                )
            )
        return dict(
            features=features,
            windows=len(windows),
            sampled_words=250 * len(windows),
            coverage_mode=(
                "all nonoverlapping complete 250-word windows"
                if budget is None
                else "fixed-budget sampled windows"
            ),
            excluded_tail_words=len(words) % 250 if budget is None else None,
            coverage=coverage,
            model_files_sha256=self.provenance,
            encoder_files_sha256=getattr(self, "encoder_provenance", {}),
            encoder_matches_training=getattr(self, "encoder_verified", False),
            measurement="Presence within a 250-word window, not sentence frequency; full-book mode excludes the final short tail",
        )
