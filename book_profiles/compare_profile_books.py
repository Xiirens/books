"""Compare two books and preserve supporting text examples."""

import argparse
import json
import hashlib
from pathlib import Path
from sklearn.metrics.pairwise import cosine_distances
from .book_io import read_book
from .structural_profile import sample_windows, extract
from .semantic_inference import SemanticPredictor
from .lexical_profile import encode, explain_pair, HASHING_CONFIG


def compare(
    book_a,
    book_b,
    model_dir,
    schema_path,
    calibration_path,
    budget=1000,
    device=None,
    whole_book=False,
    window_model=None,
    profile_comparator=None,
    window_encoder=None,
):
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    calibration_file = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    assert (
        calibration_file["config"] == HASHING_CONFIG
    ), "Calibration uses a different representation"
    calibration = calibration_file["methods"]["raw_logtf"]
    threshold = calibration["calibration"]["threshold"]
    fold_thresholds = [f["metrics"]["threshold"] for f in calibration["folds"]]
    predictor = SemanticPredictor(model_dir, device)
    window_predictor = None
    if window_model:
        from .window_inference import WindowPredictor

        window_predictor = WindowPredictor(window_model, device, window_encoder)
    books = []
    blocks = []
    raw_texts = []
    for path in [book_a, book_b]:
        text, origin = read_book(Path(path))
        windows = sample_windows(text, budget)
        raw_texts.append(text)
        blocks.append([w["text"] for w in windows])
        local = predictor.book(text, None if whole_book else budget)
        ff = {f["id"]: f for f in local["features"]}
        features = []
        for f in schema:
            result = ff.get(
                f["id"],
                dict(
                    id=f["id"],
                    status="contextual_head_not_connected",
                    positive_fraction=None,
                    examples=[],
                ),
            )
            features.append(dict(**result, name=f["name"], definition=f["source_definition"]))
        book = dict(
            origin=origin, semantic={**local, "features": features}, structural=extract(windows)
        )
        if window_predictor:
            book["window_profile"] = window_predictor.book(text, None if whole_book else budget)
            names = {f["id"]: f for f in schema}
            for f in book["window_profile"]["features"]:
                f.update(
                    name=names[f["id"]]["name"], definition=names[f["id"]]["source_definition"]
                )
        books.append(book)
    distance = float(cosine_distances(encode(blocks))[0, 1])
    applicable = budget == 1000
    unstable = min(fold_thresholds) <= distance <= max(fold_thresholds)
    author = dict(
        method="character 3–5 gram hashing with logTF; no IDF",
        distance=distance,
        calibration_sha256=hashlib.sha256(Path(calibration_path).read_bytes()).hexdigest(),
        threshold=threshold if applicable else None,
        threshold_source="development books only",
        predicted_same_author=bool(distance <= threshold) if applicable else None,
        development_threshold_range=[min(fold_thresholds), max(fold_thresholds)],
        decision_changes_across_development_thresholds=unstable if applicable else None,
        evaluation_status="experimental method with development-calibrated threshold",
        interpretation="A binary experimental decision, not probability of common authorship. Semantic features are not included in this distance.",
    )
    author["representation_explanation"] = explain_pair(blocks)
    differences = []
    frequency_differences = []
    for a, b in zip(books[0]["semantic"]["features"], books[1]["semantic"]["features"]):
        x, y = (a.get("positive_fraction"), b.get("positive_fraction"))
        differences.append(
            dict(
                id=a["id"],
                name=a["name"],
                a=x,
                b=y,
                difference=y - x if x is not None and y is not None else None,
            )
        )
        q, r = (a.get("inverse_weight_mean_score"), b.get("inverse_weight_mean_score"))
        frequency_differences.append(
            dict(
                id=a["id"],
                name=a["name"],
                a=q,
                b=r,
                difference=r - q if q is not None and r is not None else None,
            )
        )
    result = dict(
        version="book_profile_comparison_v4",
        budget_words_per_book=budget,
        books=books,
        authorship=author,
        differences=differences,
        frequency_differences=frequency_differences,
        display_measurement="inverse_weight_mean_score; firing fractions retained separately",
        annotation_origin="trained against assistant agreement, under ongoing label audit",
        meaning="Textual features and observed writing measurements; author identity and personality are not directly inferred from individual feature labels.",
    )
    if profile_comparator:
        result["profile_authorship"] = profile_comparator.compare(*raw_texts, budget)
        names = {r["id"]: r["name"] for r in schema}
        for r in result["profile_authorship"].get("contributions", []):
            r["name"] = names[r["id"]]
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("book_a", type=Path)
    p.add_argument("book_b", type=Path)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--schema", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--budget", type=int, default=1000)
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--whole-book",
        action="store_true",
        help="Profile every sentence; author comparison still uses the calibrated word budget",
    )
    p.add_argument(
        "--window-model",
        type=Path,
        help="Optional separately evaluated 52-feature window classifier",
    )
    p.add_argument(
        "--window-encoder", type=Path, help="Local encoder path override for portable model bundles"
    )
    p.add_argument("--profile-model", type=Path)
    p.add_argument("--profile-bundle", type=Path)
    p.add_argument("--profile-metric", type=Path)
    a = p.parse_args()
    profile_comparator = None
    if any([a.profile_model, a.profile_bundle, a.profile_metric]):
        if not all([a.profile_model, a.profile_bundle, a.profile_metric]):
            p.error("Profile comparison requires model, bundle and metric together")
        from .profile_authorship import ProfileComparator

        profile_comparator = ProfileComparator(
            a.profile_model, a.profile_bundle, a.profile_metric, a.device
        )
    result = compare(
        a.book_a,
        a.book_b,
        a.model_dir,
        a.schema,
        a.calibration,
        a.budget,
        a.device,
        a.whole_book,
        a.window_model,
        profile_comparator,
        a.window_encoder,
    )
    for d in result["differences"]:
        if d["difference"] is not None:
            print(f"{d['name']}: A={d['a']:.3f}; Б={d['b']:.3f}; разница={d['difference']:+.3f}")
    v = result["authorship"]
    print(f"Лексическое расстояние: {v['distance']:.4f}; порог: {v['threshold']}")
    if v["predicted_same_author"] is not None:
        print(
            "Решение экспериментального метода:",
            "один автор" if v["predicted_same_author"] else "разные авторы",
        )
    print(
        "Это результат исследовательского прототипа, не вероятность авторства. Цитаты и ограничения сохранены в JSON."
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
