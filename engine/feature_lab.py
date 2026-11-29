"""Model and inference for two narrative features."""
import json
from pathlib import Path
import joblib,numpy as np,torch
from torch import nn
from transformers import AutoModel
from narrative_model import tokenizer_for
from narrative_schema import CORE_IDS,rule_profile
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/feature_lab_v1'
OUT=ROOT/'results/feature_lab_v1'
LABELS=['decision','coercion']

class Encoder(nn.Module):
 def __init__(self):
  super().__init__();self.encoder=AutoModel.from_pretrained(ROOT/'models/minilm',local_files_only=True)
  self.head=nn.Linear(self.encoder.config.hidden_size,2)
 def forward(self,tokens,embedding=False):
  h=self.encoder(**tokens).last_hidden_state;m=tokens['attention_mask'].unsqueeze(-1).to(h.dtype)
  z=(h*m).sum(1)/m.sum(1).clamp(min=1)
  return z if embedding else self.head(z)

def encode(model,tok,texts,embedding=False):
 device=next(model.parameters()).device
 model.eval();pieces=[]
 with torch.inference_mode():
  for i in range(0,len(texts),32):
   batch=tok(texts[i:i+32],padding=True,truncation=False,return_tensors='pt')
   if batch['input_ids'].shape[1]>128:raise ValueError('Фрагмент длиннее 128 токенов. Сократите его; обрезание отключено.')
   pieces.append(model({k:v.to(device) for k,v in batch.items()},embedding).float().cpu().numpy())
 return np.concatenate(pieces)

class Predictor:
 def __init__(self,name=None):
  torch.set_num_threads(4)
  if name is None:name=json.loads((OUT/'selected.json').read_text())['deployment']
  self.name=name;self.model=None;self.tok=None;self.heads=None
  if name=='tfidf':self.bundle=joblib.load(OUT/'tfidf.joblib')
  elif name=='frozen' or name.startswith('finetune_'):
   self.model=Encoder();self.tok=tokenizer_for('minilm')
   if name=='frozen':self.heads=joblib.load(OUT/'frozen.joblib')
   else:self.model.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True)['state_dict'])
   self.model.to('cuda' if torch.cuda.is_available() else 'cpu').eval()
  elif name!='rules':raise ValueError(name)
 def predict(self,texts):
  if not texts or any(not t.strip() for t in texts):raise ValueError('Пустой текст')
  if self.name=='rules':return np.array([rule_profile(t)['labels'] for t in texts])[:,[CORE_IDS.index(39),CORE_IDS.index(40)]]
  if self.name=='tfidf':
   x=self.bundle['vectorizer'].transform(texts);return np.stack([h.predict_proba(x)[:,1] for h in self.bundle['heads']],axis=1)
  x=encode(self.model,self.tok,texts,embedding=self.name=='frozen')
  if self.heads:return np.stack([h.predict_proba(x)[:,1] for h in self.heads],axis=1)
  return 1/(1+np.exp(-x))

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--a',default='Я решил остаться дома.')
 parser.add_argument('--b',default='Никто не заставлял меня оставаться дома.')
 parser.add_argument('--model',default=None)
 args=parser.parse_args();predictor=Predictor(args.model)
 print('Модель:',predictor.name)
 for name,text,p in zip(['А','Б'],[args.a,args.b],predictor.predict([args.a,args.b])):
  print(name+': '+text)
  print('  Решение %.3f; приказ/принуждение %.3f'%tuple(p))
 print('Пилот по двум признакам. Оценки не являются вероятностью авторства. Человеческая проверка разметки ещё не выполнена.')
