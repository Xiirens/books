"""Stable feature identifiers; definitions live in the unchanged schema JSON."""

ALL_FEATURE_IDS = tuple((k for k in range(1, 54) if k != 28))
FEATURE_IDS = sorted(set(range(1, 13)) | set(range(14, 21)) | set(range(24, 28)))
CONTEXT_FEATURE_IDS = tuple((k for k in ALL_FEATURE_IDS if k not in FEATURE_IDS))
