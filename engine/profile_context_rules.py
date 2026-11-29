"""Linguistic rules with matched text spans."""
import re
from razdel import sentenize
from narrative_schema import parse_word,LEXICON

FEATURES=[1,4,5,12,18,19,39,40]
WORDS={key:set(LEXICON.get(key,'').split()) for key in FEATURES}
WORDS[1].update('высота возвыситься возвышение поднять поднимать взлетать крыша небеса'.split())
WORDS[4].update('передняя спальня гостиная прихожая контора усадьба замок крепость имение трактир гостиница деревенька переулок столица страна деревушка балкон терраса чердак подвал комната'.split())
WORDS[5].update('калитка дверца дверка мостик переход проём проем переправа лестничный'.split())
WORDS[12].update('возразить произносить заметить молвить проговорить вскрикнуть восклицать шепнуть произнести беседовать разговаривать приказать велеть потребовать проговорить'.split())
WORDS[18].update('мундир кафтан сюртук жилет галстук башмак ботинок шуба шинель тужурка воротник рукав шея плечо рука нога грудь рост фигура лицо бледность румянец морщина локон кудри'.split())
WORDS[19].update('знать сознавать сознание осознавать подозревать размышлять задуматься задумываться соображать намерение намереваться догадаться удивляться удивиться стыдиться сердиться злиться раздражение обида сожалеть жалеть печаль печалиться скучать тоска тосковать уверенность уверенный убеждение тревога тревожиться тревожный удовольствие интерес отчаяние отчаянный восторг обрадоваться огорчиться смутиться смущение волнение волноваться совесть ненависть любовь жалость опасение опасаться недоумение сомнение'.split())
DECISIONS=set('решить решать решиться выбрать выбирать предпочесть предпочитать постановить отказаться отказываться'.split())
PRESSURE=set('заставить заставлять приказать приказывать велеть обязать обязывать принудить принуждать потребовать требовать запретить запрещать вынудить вынуждать'.split())
COMPUTATION=set('задача задачка уравнение пример интеграл кроссворд головоломка теорема упражнение'.split())


def tokens(text):
    return [dict(text=m.group(),start=m.start(),end=m.end(),lemma=parse_word(m.group())[0],pos=parse_word(m.group())[1])
        for m in re.finditer(r'[А-Яа-яЁё]+',text)]


def negated(ts,i):
    """Local event negation; complements after a trigger have a separate scope."""
    prior=[t['text'].lower() for t in ts[max(0,i-3):i]]
    if len(prior)>=3 and prior[-3]=='не' and prior[-2] in {'мог','могла','могли','могу','смог','смогла'} and prior[-1]=='не':
        return False
    return bool(prior and (prior[-1]=='не' or (len(prior)>1 and prior[-2]=='не' and prior[-1] in {'сразу','вполне','окончательно','сам'})))


def profile(text):
    if not text.strip():raise ValueError('Пустой текст')
    accepted={key:[] for key in FEATURES};rejected={key:[] for key in FEATURES}
    def record(key,sentence,ts,i,reason,positive=True,end=None):
        lo=max(0,i-2);hi=min(len(ts),i+4) if end is None else end
        a=sentence.start+ts[lo]['start'];b=sentence.start+ts[hi-1]['end']
        item=dict(start=a,end=b,text=text[a:b],trigger=ts[i]['text'],reason=reason,
            source='context_rule',rule_version='1.0')
        (accepted if positive else rejected)[key].append(item)
    for sent in sentenize(text):
        ts=tokens(sent.text)
        for i,t in enumerate(ts):
            lemma=t['lemma'];pos=t['pos'];near=[x['lemma'] for x in ts[max(0,i-3):i+5]]
            before=[x['lemma'] for x in ts[max(0,i-3):i]]
            after=[x['lemma'] for x in ts[i+1:i+5]]
            # Spatial mention is not cancelled by negation of an event: no door still mentions a door.
            for key in [1,4,5,18]:
                if lemma not in WORDS[key] and t['text'].lower() not in WORDS[key]:continue
                reason='Лексическое указание по словарю признака';positive=True
                if key==1 and lemma=='над' and set(before)&{'думать','размышлять','работать','задуматься','смеяться','издеваться'}:
                    positive=False;reason='«Над» при глаголе умственной работы/отношения не считается направлением вверх'
                if key==5 and (set(after)&{'браузер','программа','расписание','возможность','душа'}):
                    positive=False;reason='Непространственное значение объекта перехода'
                if key==18 and ((lemma in {'рука','нога'} and set(near)&{'дело','дойти','пойти','из'}) or
                    (lemma=='лицо' and set(near)&{'действующий','официальный','юридический'}) or
                    (lemma=='глаз' and set(near)&{'общество','закон','мнение'})):
                    positive=False;reason='Вероятное устойчивое выражение, а не внешний портрет'
                record(key,sent,ts,i,reason,positive)
            if lemma=='работа' and i>0 and ts[i-1]['text'].lower() in {'на','с'}:
                if t['text'].lower()=='работе' or set(before)&{'идти','пойти','прийти','вернуться','опоздать','поехать','быть'}:
                    record(4,sent,ts,i,'«Работа» в конструкции местонахождения/перемещения')
            if lemma in WORDS[12] and pos in {'VERB','INFN','PRTS'}:
                if lemma=='заметить' and not re.search(r'[:«»"—]',sent.text):continue
                record(12,sent,ts,i,'Назван речевой акт' if not negated(ts,i) else 'Отрицание речевого акта',not negated(ts,i))
            if lemma in WORDS[19]:
                record(19,sent,ts,i,'Назван внутренний предикат или переживание; отрицательное состояние тоже может описывать внутренний план')
            if lemma in DECISIONS and pos in {'VERB','PRTS'}:
                positive=True;reason='Глагол выбора/отказа'
                if negated(ts,i):positive=False;reason='Отрицание акта выбора, а не действия внутри решения'
                elif lemma in {'решить','решать'} and set(after)&COMPUTATION:
                    positive=False;reason='Решение задачи/вычисление не приравнивается к выбору действия'
                elif lemma in {'отказаться','отказываться'} and set(before)&{'двигатель','мотор','машина','компьютер'}:
                    positive=False;reason='Технический отказ устройства, не внутренний выбор'
                record(39,sent,ts,i,reason,positive)
            if lemma in {'принять','принимать','сделать'} and pos=='VERB' and set(after[:2])&{'решение','выбор'}:
                record(39,sent,ts,i,'Выраженный акт принятия решения/выбора',not negated(ts,i))
            if lemma=='стать' and t['text'].lower() in {'стану','станем'} and i>0 and ts[i-1]['text'].lower()=='не' and any(x['pos']=='INFN' for x in ts[i+1:i+4]):
                record(39,sent,ts,i,'Заявленный отказ от действия «не стану + инфинитив»')
            if lemma in PRESSURE and pos in {'VERB','PRTS','PRTF'}:
                record(40,sent,ts,i,'Названо обязательное внешнее воздействие' if not negated(ts,i) else 'Отрицание внешнего воздействия',not negated(ts,i))
            if lemma in {'разрешить','позволить'} and pos=='VERB' and negated(ts,i):
                record(40,sent,ts,i,'Отказ в разрешении интерпретируется как запрет')
            if lemma=='прийтись' and any(x['pos']=='INFN' for x in ts[i+1:i+7]) and not(set(after[:2])&{'душа','вкус'}):
                record(40,sent,ts,i,'Вынужденная необходимость «пришлось + инфинитив»',not negated(ts,i))
            if lemma in {'приказ','требование','распоряжение'} and i>0 and ts[i-1]['lemma']=='по':
                record(40,sent,ts,i,'Действие по внешнему приказу/требованию')
            if lemma=='угроза' and i>0 and ts[i-1]['lemma']=='под':
                record(40,sent,ts,i,'Действие под угрозой')
            if t['text'].lower() in {'вынужден','вынуждена','вынуждены','обязан','обязана','обязаны'}:
                record(40,sent,ts,i,'Явная обязательность/вынужденность',not negated(ts,i))
        # Dialogue markers identify candidate speech spans.
        if ts and re.match(r'^\s*[—–-]\s*\S',sent.text):
            record(12,sent,ts,0,'Реплика, оформленная начальным тире')
    return dict(feature_ids=FEATURES,labels=[int(bool(accepted[k])) for k in FEATURES],
        evidence={str(k):accepted[k] for k in FEATURES},excluded={str(k):rejected[k] for k in FEATURES},
        caveat='Эвристические правила с локальным контекстом. Отсутствие срабатывания не доказывает отсутствие признака.')
