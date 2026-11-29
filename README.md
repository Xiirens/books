# Языковые профили текстов

Извлечение признаков русского текста, построение профиля произведения и сравнение авторства.

## Запуск

Python 3.12. Создайте виртуальное окружение и установите зависимости:

```bash
python -m venv .venv
```

Активируйте окружение: `.venv\Scripts\Activate.ps1` в PowerShell или `source .venv/bin/activate` в macOS/Linux. Затем установите зависимости:

```bash
python -m pip install -r requirements.txt
```

В `demo.py` задаются `TEXT_A` и `TEXT_B`. Тексты также можно передать аргументами или файлами:

```bash
python demo.py --task profile
python demo.py --task agency
python demo.py --task authorship --a-file first.txt --b-file second.txt
```

Результаты сохраняются в `outputs/`. Для подробного вывода профиля добавьте `--explain`.

## Модули

| Каталог | Содержание |
|---|---|
| `engine/` | Модели извлечения признаков, правила, обучение и сравнение авторства |
| `author_profiles/` | Профили по сохранённой разметке, сравнение книг и проверка результатов |
| `author_profiles_v3/` | Структурные измерения книг: длины, пунктуация, диалоги и морфология |

Сравнение двух книг без нейросетевых весов:

```bash
python author_profiles_v3/compare_books.py first.fb2 second.fb2 --budget 1000 --output outputs/books.json
```

Поддерживаются TXT в UTF-8, FB2 и ZIP с одним FB2. В каждой книге должно быть не меньше выбранного числа слов.
