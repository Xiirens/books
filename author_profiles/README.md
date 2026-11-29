# Профили по разметке

Профиль книги содержит частоты 52 признаков по размеченным фрагментам. Модуль использует готовую разметку; извлечение признаков из нового текста выполняется отдельно.

- `profile_annotations.py` — проверка меток, согласование и расстояния.
- `evaluate_author_profiles.py` — межкнижное сравнение и базовые методы.
- `compare_saved_profiles.py` — просмотр сохранённых сравнений.
- `verify_author_study.py` — проверка целостности и воспроизводимости.
- `build_author_profile_report.py` — графики и HTML-отчёт.

```bash
python author_profiles/compare_saved_profiles.py --results path/to/results.json
python author_profiles/evaluate_author_profiles.py --study path/to/study --output outputs/profiles
```

Каталог исследования передаётся явно. Он содержит тексты, разметку, метаданные книг и протокол разбиения.
