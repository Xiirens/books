# Структурные признаки книг

`compare_books.py` сравнивает длины слов и предложений, пунктуацию, долю диалогов и морфологические частоты на одинаковом объёме текста.

```bash
python author_profiles_v3/compare_books.py first.txt second.txt --budget 1000 --output outputs/books.json
```

Зависимости: numpy, scikit-learn, razdel, pymorphy3 и lxml. Нейросетевые веса не требуются.

Эти измерения описывают форму текста. Содержательные признаки исходной схемы рассчитываются отдельными модулями.
