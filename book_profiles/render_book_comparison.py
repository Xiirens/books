"""Build a self-contained, read-only HTML view of an actual comparison JSON."""

import argparse
import html
import json
from pathlib import Path


def esc(x):
    return html.escape(str(x), quote=True)


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join(("<th>" + esc(h) + "</th>" for h in headers))
        + "</tr></thead><tbody>"
        + "".join(
            ("<tr>" + "".join(("<td>" + str(c) + "</td>" for c in row)) + "</tr>" for row in rows)
        )
        + "</tbody></table>"
    )


def fraction(feature, corrected=False):
    value = feature.get("inverse_weight_mean_score" if corrected else "positive_fraction")
    if value is None:
        return "Нет оценки"
    suffix = " срабатываний" if corrected else ""
    return f"{value:.3f} <span class='muted'>({feature['positive_sentences']} / {feature['evaluated_sentences']}{suffix})</span>"


def render(data, names=None):
    books = data["books"]
    names = names or [Path(b["origin"]["path"]).name for b in books]
    if len(books) != 2 or len(names) != 2:
        raise ValueError("Exactly two books required")
    ff = [{f["id"]: f for f in b["semantic"]["features"]} for b in books]
    auth = data["authorship"]
    decision = auth.get("predicted_same_author")
    verdict = (
        "Один автор"
        if decision is True
        else "Разные авторы" if decision is False else "Решение не рассчитано"
    )
    threshold = auth.get("threshold")
    s = '<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Сравнение книг</title>\n<style>body{font:14px/1.5 Arial,sans-serif;color:#222;max-width:1060px;margin:32px auto;padding:0 22px}h1{font-size:25px}h2{font-size:19px;margin-top:30px}h3{font-size:15px}table{width:100%;border-collapse:collapse;margin:12px 0}th,td{text-align:left;vertical-align:top;padding:7px;border-bottom:1px solid #ddd}th{font-weight:600}td:nth-child(n+2){font-variant-numeric:tabular-nums}.muted{color:#666;font-size:12px}details{margin:14px 0}summary{cursor:pointer;font-weight:600}blockquote{margin:8px 0 14px;padding:5px 14px;border-left:2px solid #bbb}code{overflow-wrap:anywhere;font-size:12px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}.bar{background:#555;height:6px;margin:3px 0;width:var(--w)}.bar.b{background:#aaa}li{margin:5px 0}@media(max-width:650px){.grid{grid-template-columns:1fr}body{padding:0 12px}td,th{padding:5px}}@media print{body{max-width:none;font-size:11px}details{break-inside:avoid}}</style>\n<h1>Сравнение двух книг</h1>'
    s += (
        '<div class="grid">'
        + "".join(
            (
                "<div><h3>"
                + letter
                + ". "
                + esc(name)
                + "</h3><p>"
                + str(b["semantic"]["encoded_sentences"])
                + " оценённых предложений; "
                + str(b["semantic"]["sampled_words"])
                + " слов в профиле.</p></div>"
                for letter, name, b in zip("АБ", names, books)
            )
        )
        + "</div>"
    )
    if auth.get("evaluation_status") == "candidate, final evaluation pending":
        s += '<p class="muted">Предварительный запуск. Эта версия модели ещё не прошла итоговую проверку на отложенных книгах.</p>'
    corrected = "frequency_differences" in data
    if corrected:
        s += "<h2>Признаки текста</h2><p>Число — оценка частоты признака по средним выходам модели с поправкой на вес класса при обучении. В скобках отдельно показаны срабатывания при пороге 0,5 и число оценённых предложений. Поэтому оценка частоты не обязана совпадать с отношением чисел в скобках.</p>"
    else:
        s += "<h2>Признаки текста</h2><p>Число — доля предложений, в которых модель отметила признак. В скобках — число срабатываний и число оценённых предложений.</p>"
    usable = [
        d
        for d in data.get("frequency_differences", data["differences"])
        if d["difference"] is not None
    ]
    ordered = sorted(usable, key=lambda d: (-abs(d["difference"]), d["id"]))
    rows = []
    for d in ordered:
        k = d["id"]
        a, b = (ff[0][k], ff[1][k])
        bars = f"""<div class="bar" style="--w:{100 * d['a']:.2f}%"></div><div class="bar b" style="--w:{100 * d['b']:.2f}%"></div>"""
        rows.append(
            [
                esc(d["name"]) + bars,
                fraction(a, corrected),
                fraction(b, corrected),
                f"{d['difference']:+.3f}",
            ]
        )
    s += table(["Признак", "А", "Б", "Б − А"], rows)
    s += '<p class="muted">Строки упорядочены по величине различия. Тёмная полоса — А, светлая — Б. Это оценки модели; срабатывания можно проверить по цитатам ниже. Названия признаков сохранены из исходной схемы.</p>'
    s += "<h2>Примеры срабатываний</h2><p>Для каждого признака выбраны предложения с наибольшими оценками модели.</p>"
    for d in ordered:
        k = d["id"]
        s += (
            "<details><summary>"
            + esc(d["name"])
            + "</summary><p>"
            + esc(ff[0][k].get("definition", ""))
            + '</p><div class="grid">'
        )
        for letter, features in zip("АБ", ff):
            s += "<div><h3>" + letter + "</h3>"
            for e in features[k].get("examples", []):
                s += (
                    "<blockquote>"
                    + esc(e["text"])
                    + '</blockquote><p class="muted">Позиции '
                    + str(e["start"])
                    + "–"
                    + str(e["end"])
                    + " в нормализованном тексте.</p>"
                )
                if e.get("context"):
                    s += (
                        "<details><summary>Контекст цитаты</summary><blockquote>"
                        + esc(e["context"])
                        + '</blockquote><p class="muted">Исходный фрагмент для проверки смысла. Вход модели ограничен числом токенов и может быть короче.</p></details>'
                    )
            if not features[k].get("examples"):
                s += "<p>Нет положительных срабатываний.</p>"
            s += "</div>"
        s += "</div></details>"
    unavailable = [
        f
        for f in books[0]["semantic"]["features"]
        if f.get("positive_fraction") is None or ff[1][f["id"]].get("positive_fraction") is None
    ]
    s += (
        "<details><summary>Остальные признаки схемы: "
        + str(len(unavailable))
        + "</summary><p>Для этих координат нет сопоставимых оценок в данном запуске. Пропуск не означает отсутствие признака.</p>"
    )
    s += (
        table(
            ["ID", "Признак", "Определение"],
            [[str(f["id"]), esc(f["name"]), esc(f.get("definition", ""))] for f in unavailable],
        )
        + "</details>"
    )
    if all(("window_profile" in b for b in books)):
        s += "<h2>Признаки фрагментов</h2><p>Отдельная оценка по окнам длиной 250 слов. Числа показывают долю выбранных окон со срабатыванием. Это другая единица измерения, чем предложения в таблице выше.</p>"
        wf = [{f["id"]: f for f in b["window_profile"]["features"]} for b in books]
        rows = []
        for k, a in wf[0].items():
            b = wf[1][k]
            if a["positive_fraction"] is None or b["positive_fraction"] is None:
                continue
            rows.append(
                [
                    esc(a["name"]),
                    f"{a['positive_windows']} / {a['evaluated_windows']}",
                    f"{b['positive_windows']} / {b['evaluated_windows']}",
                ]
            )
        s += table(["Признак", "Окна А", "Окна Б"], rows)
        s += "<details><summary>Окна с положительными оценками</summary><p>Показан целый фрагмент, получивший положительную оценку. Модель не выделяет внутри него точную причину срабатывания.</p>"
        for k, a in wf[0].items():
            if not any((f[k]["examples"] for f in wf)):
                continue
            s += "<details><summary>" + esc(a["name"]) + "</summary>"
            for letter, f in zip("АБ", wf):
                for quote in f[k]["examples"]:
                    s += "<p>" + letter + "</p><blockquote>" + esc(quote["text"]) + "</blockquote>"
            s += "</details>"
        s += "</details>"
    s += (
        "<h2>Сопоставление авторства</h2><p><strong>"
        + verdict
        + "</strong> — решение экспериментального метода.</p>"
    )
    s += "<p>Символьное расстояние: <strong>" + f"{auth['distance']:.4f}" + "</strong>. "
    s += (
        "Порог: " + f"{threshold:.4f}" + ".</p>"
        if threshold is not None
        else "Для этого объёма порог не задан.</p>"
    )
    if auth.get("decision_changes_across_development_thresholds"):
        s += "<p>Решение меняется при порогах из разных разработочных разбиений. Эта пара находится в неустойчивой области.</p>"
    s += (
        "<p>Для сравнения взято по "
        + str(data["budget_words_per_book"])
        + " слов. Здесь используются частоты сочетаний символов, а не признаки из таблицы выше. Значение не является вероятностью общего авторства.</p>"
    )
    explanation = auth.get("representation_explanation", {})
    if explanation:
        s += (
            "<details><summary>Что внесло вклад в символьное расстояние</summary><p>Ниже компоненты расстояния между нормированными векторами: ½(a − b)². Они показывают различия в написании, включая имена и тематическую лексику.</p><pre>"
            + esc(
                json.dumps(
                    explanation.get("largest_distance_terms", []), ensure_ascii=False, indent=2
                )
            )
            + "</pre></details>"
        )
    profile_result = data.get("profile_authorship")
    if profile_result:
        s += "<h2>Сравнение по описательным признакам</h2>"
        unweighted = profile_result.get("unweighted_distance")
        if unweighted:
            s += (
                "<p>Среднее различие координат: "
                + f"{unweighted['distance']:.4f}"
                + "; порог: "
                + f"{unweighted['threshold']:.4f}"
                + ". При таком сравнении все признаки имеют одинаковый вес. Решение: <strong>"
                + ("один автор" if unweighted["same_author"] else "разные авторы")
                + "</strong>.</p>"
            )
        if profile_result["status"] == "ok":
            decision = profile_result["metric"]["same_author"]
            s += (
                "<p>С обученными весами различий: <strong>"
                + ("один автор" if decision else "разные авторы")
                + "</strong>.</p>"
            )
            s += "<p>Ниже координаты, которые сильнее всего уменьшили оценку общего авторства. Для этого сравнения используется отдельный фиксированный извлекатель признаков; его оценки приведены в таблице.</p>"
            s += table(
                ["Признак", "Оценка А", "Оценка Б", "Вес", "Вклад в оценку"],
                [
                    [
                        esc(r["name"]),
                        f"{r['a']:.3f}",
                        f"{r['b']:.3f}",
                        f"{r['weight']:.3f}",
                        f"{r['logit_contribution']:.3f}",
                    ]
                    for r in profile_result["contributions"][:8]
                ],
            )
            s += "<details><summary>Расчёт сравнения</summary><p>z = b − Σ wₖ |aₖ − bₖ|. При z ≥ 0 модель выбирает общего автора. Чем больше различие признака и его вес, тем сильнее оно уменьшает z.</p>"
            s += (
                "<p>b = "
                + f"{profile_result['intercept']:.4f}"
                + ", z = "
                + f"{profile_result['metric']['logit']:.4f}"
                + ". Это пороговое решение, не вероятность авторства.</p></details>"
            )
        elif profile_result["status"] == "uninformative":
            s += "<p>Обученные веса различий оказались нулевыми. Эта версия сравнения профилей не различает пары текстов.</p>"
        else:
            s += "<p>Сравнение не рассчитано: объём текста или доступные координаты не соответствуют сохранённой модели сравнения.</p>"
    s += "<details><summary>Данные запуска</summary>"
    s += table(
        ["", "Источник", "SHA-256 текста", "Покрытие"],
        [
            [
                letter,
                esc(Path(b["origin"]["path"]).name),
                "<code>" + esc(b["origin"]["text_sha256"]) + "</code>",
                esc(b["semantic"]["coverage_mode"]),
            ]
            for letter, b in zip("АБ", books)
        ],
    )
    s += table(
        ["", "Полных предложений", "Оценено моделью", "Не поместилось в лимит токенов"],
        [
            [
                letter,
                b["semantic"]["complete_sentences"],
                b["semantic"]["encoded_sentences"],
                b["semantic"]["complete_sentences"] - b["semantic"]["encoded_sentences"],
            ]
            for letter, b in zip("АБ", books)
        ],
    )
    s += "<p>Переносы строк приведены к LF. Позиции цитат и хеш относятся к извлечённому нормализованному тексту. Разметка для обучения выполнена ассистентами; согласие проходов не заменяет проверку человеком.</p></details></html>"
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--name-a")
    p.add_argument("--name-b")
    a = p.parse_args()
    data = json.loads(a.input.read_text(encoding="utf-8"))
    names = [a.name_a, a.name_b] if a.name_a and a.name_b else None
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(render(data, names), encoding="utf-8")
    print(a.output)


if __name__ == "__main__":
    main()
