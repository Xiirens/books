"""Eight-feature text classifier."""
import os
import numpy as np
import torch
from torch import nn
import joblib
from transformers import AutoModel
from narrative_model import tokenizer_for
from narrative_schema import rule_profile, CORE_IDS
from profile_pilot import ROOT, read_json
from prepare_profile_student import FEATURES

_active = ROOT / 'results/profile_pilot_v1/active_student.json'
VERSION = os.environ.get('VKR_PROFILE_STUDENT_VERSION') or (read_json(_active)['version'] if _active.exists() else 'profile_student_v1')
if VERSION not in ('profile_student_v1', 'profile_student_v2'):
    raise ValueError('Unknown student experiment version')
DATA = ROOT / 'data' / VERSION
OUT = ROOT / 'results' / VERSION


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(ROOT / 'models/minilm', local_files_only=True)
        self.head = nn.Linear(self.encoder.config.hidden_size, len(FEATURES))

    def forward(self, inputs, embedding=False):
        h = self.encoder(**inputs).last_hidden_state
        mask = inputs['attention_mask'].unsqueeze(-1).to(h.dtype)
        z = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return z if embedding else self.head(z)


def encode(model, tokenizer, texts, embedding=False):
    device = next(model.parameters()).device
    pieces = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(texts), 24):
            tokens = tokenizer(texts[start:start+24], padding=True, truncation=False, return_tensors='pt')
            if tokens['input_ids'].shape[1] > 128:
                raise ValueError('Фрагмент длиннее 128 токенов; обрезание отключено.')
            pieces.append(model({k:v.to(device) for k,v in tokens.items()}, embedding).cpu().numpy())
    return np.concatenate(pieces)


def probabilities(heads, x):
    return np.stack([np.full(x.shape[0], h['constant']) if isinstance(h, dict)
        else h.predict_proba(x)[:,1] for h in heads], axis=1)


class Predictor:
    def __init__(self, name=None, device=None):
        torch.set_num_threads(4)
        self.version = VERSION
        self.name = name or read_json(OUT / 'selected.json')['deployment']
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = tokenizer_for('minilm')
        if self.name == 'tfidf':
            self.bundle = joblib.load(OUT / 'tfidf.joblib')
        elif self.name == 'frozen' or self.name.startswith('finetune_'):
            self.model = Encoder().to(self.device).eval()
            if self.name == 'frozen':
                self.heads = joblib.load(OUT / 'frozen.joblib')
            else:
                checkpoint = torch.load(OUT / (self.name+'.pt'), map_location='cpu', weights_only=True)
                assert checkpoint['feature_ids'] == FEATURES
                self.model.load_state_dict(checkpoint['state_dict'])
        elif self.name != 'rules':
            raise ValueError(self.name)

    def predict(self, texts):
        if not texts or any(not t.strip() for t in texts):
            raise ValueError('Нужны непустые тексты.')
        # Use the same context limits for every baseline.
        if max(len(ids) for ids in self.tokenizer(texts, truncation=False, verbose=False)['input_ids']) > 128:
            raise ValueError('Фрагмент длиннее 128 токенов. Используйте predict_document для обработки всех окон.')
        if self.name == 'rules':
            return np.array([rule_profile(t)['labels'] for t in texts])[:,[CORE_IDS.index(k) for k in FEATURES]].astype(float)
        if self.name == 'tfidf':
            return probabilities(self.bundle['heads'], self.bundle['vectorizer'].transform(texts))
        values = encode(self.model, self.tokenizer, texts, embedding=self.name == 'frozen')
        return probabilities(self.heads, values) if self.name == 'frozen' else 1 / (1 + np.exp(-np.clip(values,-40,40)))

    def predict_document(self, text):
        """Sentence-aware non-overlapping chunks; long sentences split by token offsets."""
        from razdel import sentenize
        if not text.strip():
            raise ValueError('Пустой текст')
        chunks, current = [], ''
        for sentence in sentenize(text):
            candidate = (current+' '+sentence.text).strip()
            if len(self.tokenizer(candidate, verbose=False)['input_ids']) <= 128:
                current = candidate
                continue
            if current:
                chunks.append(current)
                current = ''
            offsets = self.tokenizer(sentence.text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)['offset_mapping']
            if len(offsets) <= 126:
                current = sentence.text
            else:
                start = 0
                while start < len(offsets):
                    stop = min(start + 126, len(offsets))
                    section_text = sentence.text[offsets[start][0]:offsets[stop-1][1]]
                    # A wordpiece at the new start can retokenize into more pieces.
                    while len(self.tokenizer(section_text, verbose=False)['input_ids']) > 128:
                        stop -= 1
                        if stop <= start:
                            raise ValueError('Не удалось разбить длинное предложение без обрезания.')
                        section_text = sentence.text[offsets[start][0]:offsets[stop-1][1]]
                    chunks.append(section_text)
                    start = stop
        if current:
            chunks.append(current)
        scores = self.predict(chunks)
        weights = np.array([len(self.tokenizer(c, add_special_tokens=False)['input_ids']) for c in chunks])
        return dict(text=text, model=self.name, version=self.version, feature_ids=FEATURES,
            mean_scores=np.average(scores,axis=0,weights=weights).tolist(),
            max_scores=scores.max(axis=0).tolist(),
            positive_window_fraction=(scores>=.5).mean(axis=0).tolist(),
            chunks=[dict(text=c, tokens=int(w), scores=p.tolist()) for c,w,p in zip(chunks,weights,scores)],
            interpretation='Среднее с весом по длине окна; max и доля положительных окон диагностические. Ни один агрегат не калиброван как вероятность наличия признака во всём тексте.')
