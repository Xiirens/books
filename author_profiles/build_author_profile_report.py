"""Self-contained research report with complete profiles, distances and support."""
import argparse,base64,html,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main(study,results,out):
    report=json.loads((results/'results.json').read_text(encoding='utf-8'))
    schema=json.loads((study/'schema.json').read_text(encoding='utf-8'));names={r['id']:r['name'] for r in schema}
    refs=report['reference_books'];queries=report['query_books'];books=[b for pair in zip(refs,queries) for b in pair]
    model=report['methods']['consensus'];profiles=model['profiles'];ids=[r['id'] for r in schema]
    out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(12,15))
    mat=np.array([[profiles[b['book_id']][str(k)]['frequency'] if profiles[b['book_id']][str(k)]['frequency'] is not None else np.nan for b in books] for k in ids])
    im=ax.imshow(mat,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    ax.set_yticks(range(52),[f'{k}. {names[k]}' for k in ids],fontsize=8)
    ax.set_xticks(range(6),[b['author'].split()[-1]+('\nопорная книга' if b['role']=='reference' else '\nпроверочная книга') for b in books],fontsize=9)
    ax.set_title('Доля положительных меток среди известных: 52 признака × 6 книг')
    fig.colorbar(im,ax=ax,shrink=.5,label='Доля; неизвестные метки исключены')
    fig.tight_layout();fig.savefig(out/'profiles.png',dpi=150);plt.close(fig)
    d=np.array([[x['distance'] if x['distance'] is not None else np.nan for x in row] for row in model['distances']])
    fig,ax=plt.subplots(figsize=(8,4));im=ax.imshow(d,cmap='Greys',aspect='auto',vmin=0)
    ax.set_xticks(range(3),[b['author'].split()[-1] for b in refs]);ax.set_yticks(range(3),[b['author'].split()[-1] for b in queries])
    ax.set_xlabel('Профиль по опорной книге');ax.set_ylabel('Другая книга');ax.set_title('Расстояние между профилями: меньше — ближе')
    for i in range(3):
        for j in range(3):ax.text(j,i,'нет оценки' if np.isnan(d[i,j]) else f'{d[i,j]:.3f}',ha='center',va='center',color='white' if d[i,j] > np.nanmax(d)/2 else 'black')
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/'distances.png',dpi=160);plt.close(fig)
    def img(name):return '<img style="max-width:100%" src="data:image/png;base64,'+base64.b64encode((out/name).read_bytes()).decode()+'">'
    esc=html.escape
    def table(headers,rows):return '<table><thead><tr>'+''.join('<th>'+esc(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
    rr=model['retrieval'];bb=report['lexical_baseline']['retrieval'];ss=report['methods']['first_pass_sensitivity']['retrieval'];ll=report['length_control']['retrieval']
    support=[]
    for q in report['annotation_quality']:
        support.append([q['id'],names[q['id']],q['agreed_positive'],q['agreed_negative'],q['unknown_or_disagreement'],f"{q['agreement_both_known']:.2f}" if q['agreement_both_known'] is not None else '—'])
    comparisons=[]
    for i,q in enumerate(queries):
        target=next(j for j,r in enumerate(refs) if r['author']==q['author']);reference=refs[target]
        x=profiles[reference['book_id']];y=profiles[q['book_id']]
        eligible=[k for k in ids if x[str(k)]['known']>=6 and y[str(k)]['known']>=6]
        top=sorted(eligible,key=lambda k:abs(x[str(k)]['frequency']-y[str(k)]['frequency']),reverse=True)[:5]
        comparisons.append('<h3>'+esc(q['author'])+'</h3><p>'+esc(reference['title']+' → '+q['title'])+'</p>'+table(['Признак','Опорная книга','Проверочная книга','Известных меток'],[[names[k],f"{x[str(k)]['frequency']:.2f}",f"{y[str(k)]['frequency']:.2f}",f"{x[str(k)]['known']}/10; {y[str(k)]['known']}/10"] for k in top]))
    evidence=[];cons=json.loads((results/'consensus_annotations.json').read_text(encoding='utf-8'))
    # Choose examples by stable id order, not by retrieval success.
    for row in sorted(cons,key=lambda r:r['id']):
        positives=[f for f in row['features'] if f['value']==1 and f['id'] in (19,38,39,40,45,49,53)]
        if positives:
            f=positives[0];evidence.append([row['id'],names[f['id']],' / '.join(f['evidence'])])
        if len(evidence)==6:break
    sources=json.loads((study/'bibliographic_verification.json').read_text(encoding='utf-8'))
    links=''.join('<li><a href="'+esc(s['url'])+'">'+esc(s['author']+' — '+s['title'])+'</a></li>' for s in sources)
    text='''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Первые профили авторов</title><style>body{font:16px/1.6 Arial;max-width:1080px;margin:36px auto;padding:0 24px;color:#222}h1{font-size:28px}h2{font-size:22px;margin-top:36px}h3{font-size:18px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}pre{white-space:pre-wrap;background:#f4f4f4;padding:18px}summary{cursor:pointer}a{color:#333}.note{color:#555}</style>
<h1>Первые профили авторов по книгам</h1><p>Исследовательский пилот · 29 ноября 2026</p>
<p>Проверяем, похожи ли описания разных книг одного автора по 52 именованным признакам. Профили построены по разметке фрагментов ассистентами, а не новой обученной нейросетью.</p>
<h2>Материал и проверка</h2><p>Три автора, по две книги одного цикла. Из каждой книги заранее выбраны десять непересекающихся фрагментов по 220–331 слову. Одна книга задаёт профиль автора, другая используется как запрос: выбираем ближайший из трёх опорных профилей. Имена авторов и роли книг не сообщались разметчикам.</p>'''
    text+=table(['Автор','Опорная книга','Проверочная книга'],[[r['author'],r['title'],q['title']] for r,q in zip(refs,queries)])
    text+='<h2>Результат</h2>'+table(['Метод','Верно определённых авторов','Отвечено'],[['Профиль: согласованные метки',f"{rr['correct']} из {rr['total']}",rr['answered']],['TF-IDF: лексическая базовая линия',f"{bb['correct']} из {bb['total']}",bb['answered']],['Только средняя длина фрагмента: контроль',f"{ll['correct']} из {ll['total']}",ll['answered']],['Профиль: только первый проход, проверка чувствительности',f"{ss['correct']} из {ss['total']}",ss['answered']]])
    text+=f"<p>По согласованной разметке ближайший профиль принадлежит нужному автору в {rr['correct']} из {rr['total']} случаев. "
    text+='Здесь всего три проверочных книги. Это результат конкретного сопоставления, а не оценка качества на всех авторах. Общий цикл, персонажи и мир книги могут давать сходство наряду с манерой письма.</p>'
    text+='<p><strong>В этой проверке распознавание автора по профилю не подтвердилось.</strong> TF-IDF сопоставил все три книги, но внутри одного цикла этому могут помогать общие имена и сюжетная лексика. Это ещё не проверка устойчивого авторского стиля.</p>'
    text+=img('distances.png')
    text+=table(['Проверочная книга','Число сравнимых координат с опорными профилями'],[[q['author'],', '.join(str(d['comparable_features']) for d in model['distances'][i])] for i,q in enumerate(queries)])
    text+=table(['Проверочная книга','Ближайший профиль','Ранг нужного автора','Статус'],[[q['author'],', '.join(q.get('nearest_authors',[])),q.get('rank','—'),q['status']] for q in rr['queries']])
    text+='''<h2>Что означает профиль</h2><pre>p(book, k) = число фрагментов с меткой 1 / число фрагментов с известной меткой
d(A, B) = среднее |p(A, k) − p(B, k)| по сравнимым координатам</pre><p>Координата сравнима, когда в каждой книге известны хотя бы 6 из 10 меток. Для сравнения нужны минимум 26 координат. Неизвестные метки не превращаются в нули. Правила расчёта и выбор книг зафиксированы до разметки.</p>'''
    text+=img('profiles.png')
    text+='<h2>Различия между книгами одного автора</h2><p>Ниже пять наибольших различий в каждой паре. Они выбраны только для описания результата; отбор не использовался для настройки расстояния.</p>'+''.join(comparisons)
    text+='<h2>Примеры оснований разметки</h2>'+table(['Фрагмент','Признак','Цитаты из предоставленного текста'],evidence)
    text+='<h2>Качество и покрытие разметки</h2><p>Каждый фрагмент размечен дважды разными рабочими ролями ассистента. Второй проход не видел первый. Скрыты метаданные, но содержание не анонимизировано: узнаваемые имена персонажей остаются. Совпадение ответов не доказывает правильность: систематические ошибки моделей могут совпадать. Спорные и неопределённые метки исключены из частот.</p>'
    text+='<p>У 12 признаков встретился только один согласованный класс: восемь не имеют отрицательных примеров, четыре — положительных. Такая координата почти не помогает различать эти книги. Наличие признака в окне из нескольких абзацев может быть слишком грубым измерением: частые признаки насыщаются, а редкие события не попадают в окно.</p><p>Распределение фрагментов между разметчиками не сбалансировано по книгам. Человеческой проверки меток пока нет; согласованность двух проходов не заменяет её.</p>'
    text+='<details><summary>Все 52 признака: положительные, отрицательные и неизвестные метки</summary>'+table(['ID','Признак','Согласованные 1','Согласованные 0','Неизвестно / разногласие','Согласие среди известных'],support)+'</details>'
    text+='''<h2>Что проверять дальше</h2><p>Проверить человеком спорные признаки и небольшую контрольную выборку. Для локальных признаков проверить частоты по предложениям и абзацам, для целей и исходов действий — более длинные эпизоды. Это отдельный будущий эксперимент, текущие оценки не пересчитываются под лучший результат. Добавить книги вне одного цикла и новых авторов; повторить сопоставление без изменения зафиксированного протокола. После проверки разметимости обучать модель извлечения признаков и измерять, насколько её ошибки изменяют авторский профиль.</p><p>Здесь ещё нет универсального профиля личности, проверки любых жанров или надёжного анализа изменений автора во времени. Есть воспроизводимое сопоставление профилей конкретных произведений.</p><h2>Библиографическая проверка</h2><ul>'''+links+'</ul></html>'
    (out/'author_profiles.html').write_text(text,encoding='utf-8')
    print(out/'author_profiles.html')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.study,a.results,a.out)
