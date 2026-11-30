"""Run a saved book comparison configuration from the command line."""

import argparse
import json
from pathlib import Path
from .compare_profile_books import compare
from .render_book_comparison import render


def main():
    parser = argparse.ArgumentParser(
        description="Сравнение двух книг: признаки, цитаты и авторство."
    )
    parser.add_argument("book_a", type=Path)
    parser.add_argument("book_b", type=Path)
    parser.add_argument("--config", type=Path, default=Path("models/books/config.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/comparison.html"))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument(
        "--whole-book", action="store_true", help="Обработать все предложения книги"
    )
    args = parser.parse_args()
    if not args.config.is_file():
        parser.error(f"Не найден файл конфигурации: {args.config}")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    base = args.config.resolve().parent

    def location(key, required=False):
        value = config.get(key)
        if value is None:
            if required:
                parser.error(f"В конфигурации отсутствует поле {key}")
            return None
        path = Path(value)
        path = path if path.is_absolute() else base / path
        if not path.exists():
            parser.error(f"Не найден {key}: {path}")
        return path

    model = location("sentence_model", True)
    calibration = location("lexical_calibration", True)
    schema = location("schema") or Path(__file__).with_name("schema.json")
    window_model = location("window_model")
    window_encoder = location("window_encoder")
    profile_paths = [location(k) for k in ["profile_model", "profile_bundle", "profile_metric"]]
    if any(profile_paths) and (not all(profile_paths)):
        parser.error("Для сравнения профилей нужны profile_model, profile_bundle и profile_metric")
    for path in [args.book_a, args.book_b]:
        if not path.is_file():
            parser.error(f"Не найдена книга: {path}")
    if args.output.suffix.lower() != ".html":
        parser.error("--output должен указывать на HTML-файл")
    inputs = {
        p.resolve()
        for p in [args.book_a, args.book_b, args.config, schema, calibration, *profile_paths]
        if p is not None
    }
    if any((p.resolve() in inputs for p in [args.output, args.output.with_suffix(".json")])):
        parser.error("Выходной файл совпадает с входным")
    comparator = None
    if all(profile_paths):
        from .profile_authorship import ProfileComparator

        comparator = ProfileComparator(*profile_paths, device=args.device)
    print("Читаю книги и рассчитываю признаки...", flush=True)
    result = compare(
        args.book_a,
        args.book_b,
        model,
        schema,
        calibration,
        device=args.device,
        whole_book=args.whole_book,
        window_model=window_model,
        window_encoder=window_encoder,
        profile_comparator=comparator,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(result), encoding="utf-8")
    json_path = args.output.with_suffix(".json")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Готово:", args.output.resolve())
    print("Оценки частот признаков с поправкой на вес класса:")
    for feature in result["frequency_differences"]:
        if feature["difference"] is not None:
            print(f"{feature['name']}: А={feature['a']:.3f}; Б={feature['b']:.3f}")
    author = result["authorship"]
    if author["predicted_same_author"] is not None:
        print(
            "Символьная модель:",
            "один автор" if author["predicted_same_author"] else "разные авторы",
        )
    print("Подробности и цитаты сохранены в HTML и JSON.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
