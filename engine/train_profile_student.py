"""Masked-label real-text training, selection on validation only, final held-author test."""
import gc
import hashlib
import random
import time
import sys
import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix, balanced_accuracy_score
from profile_pilot import read_json, save_json
from profile_student import DATA, OUT, FEATURES, VERSION, Encoder, Predictor, encode, probabilities, tokenizer_for


def labels(rows):
    return np.array([[np.nan if v is None else v for v in r['labels']] for r in rows], dtype=np.float32)


def metrics(y, scores):
    rows = []
    for j, key in enumerate(FEATURES):
        keep = np.isfinite(y[:,j])
        yy = y[keep,j].astype(int)
        pred = (scores[keep,j] >= .5).astype(int)
        eligible = len(set(yy)) == 2
        rows.append(dict(id=key, n=int(keep.sum()), positive=int(yy.sum()), negative=int((yy==0).sum()),
            unknown=int((~keep).sum()), eligible=eligible,
            f1=float(f1_score(yy,pred,zero_division=0)) if len(yy) else None,
            precision=float(precision_score(yy,pred,zero_division=0)) if len(yy) else None,
            recall=float(recall_score(yy,pred,zero_division=0)) if len(yy) else None,
            balanced_accuracy=float(balanced_accuracy_score(yy,pred)) if eligible else None,
            confusion=confusion_matrix(yy,pred,labels=[0,1]).tolist() if len(yy) else [[0,0],[0,0]]))
    eligible = [r['f1'] for r in rows if r['eligible']]
    balanced = [r['balanced_accuracy'] for r in rows if r['eligible']]
    known = np.isfinite(y)
    return dict(macro_f1_eligible=float(np.mean(eligible)) if eligible else None,
        macro_balanced_accuracy=float(np.mean(balanced)) if balanced else None,
        eligible_features=len(eligible), features=rows, n=len(y),
        known_label_accuracy=float(((scores>=.5)[known]==y[known]).mean()) if known.any() else None)


def heads_fit(x,y):
    heads = []
    for j in range(len(FEATURES)):
        keep = np.isfinite(y[:,j])
        yy = y[keep,j]
        if len(set(yy)) < 2:
            heads.append(dict(constant=float(yy.mean()) if len(yy) else .5, unsupported=True))
        else:
            heads.append(LogisticRegression(C=1, max_iter=2000, class_weight='balanced', random_state=42).fit(x[keep],yy))
    return heads


def masked_bce(logits, y, pos_weight=None):
    mask = torch.isfinite(y)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y.nan_to_num(), reduction='none',pos_weight=pos_weight)
    return loss[mask].mean()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'test.json').exists():
        raise RuntimeError('Final test already exists; create a new version rather than tuning this test.')
    if not torch.cuda.is_available():
        raise RuntimeError('This training run expects CUDA; inference supports CPU.')
    torch.set_num_threads(4)
    started = time.time()
    import transformers,sklearn
    assembled = read_json(DATA/'assembled.json')
    manifest = read_json(DATA/'manifest.json')
    v2 = VERSION == 'profile_student_v2'
    max_epochs, patience = (20,4) if v2 else (15,3)
    assert hashlib.sha256((DATA/'POLICY.txt').read_text(encoding='utf-8').encode('utf-8')).hexdigest() == manifest['policy_sha256'], 'Annotation policy changed after locking'
    for split, digest in assembled['sha256'].items():
        assert hashlib.sha256((DATA/f'{split}.json').read_bytes()).hexdigest() == digest
    train,val = read_json(DATA/'train.json'),read_json(DATA/'validation.json')
    xt,xv = [r['text'] for r in train],[r['text'] for r in val]
    yt,yv = labels(train),labels(val)
    save_json(OUT/'protocol.json',dict(data_manifest=manifest,data_hashes=assembled['sha256'],
        encoder='local pretrained multilingual MiniLM; fresh8-output head; NOT old weak-label checkpoint',
        seeds=[42,43,44],max_epochs=max_epochs,patience=patience,encoder_lr=1e-5,head_lr=3e-4,batch_size=16,
        loss='BCE masked for unknown labels; positive weights neg/pos clipped[1,10]' if v2 else 'BCE masked for unknown labels, train positive weights sqrt(negative/positive) clipped[1,5]; unweighted validation BCE',
        checkpoint='maximum validation macroF1, tie-break lower BCE' if v2 else 'minimum unweighted validation BCE per seed',
        family='highest validation macro-positive-F1 over labels with both classes; fine-tune mean of3seeds; seed42 fixed for deployment',
        threshold=.5,test='read predictions only after selected.json is written; no test-based threshold/model tuning',
        device=torch.cuda.get_device_name(0),precision='float32',max_tokens=128,
        environment=dict(python=sys.version,torch=torch.__version__,transformers=transformers.__version__,sklearn=sklearn.__version__,numpy=np.__version__),
        code_sha256={path:hashlib.sha256((DATA.parent.parent/path).read_bytes()).hexdigest() for path in ['profile_student.py','train_profile_student.py','assemble_profile_student.py']}))
    vectorizer = TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=30000,sublinear_tf=True)
    tx=vectorizer.fit_transform(xt)
    heads=heads_fit(tx,yt)
    joblib.dump(dict(vectorizer=vectorizer,heads=heads),OUT/'tfidf.joblib')
    validation={name:metrics(yv,Predictor(name).predict(xv)) for name in ['rules','tfidf']}
    majority=(np.nanmean(yt,axis=0)>=.5).astype(float)
    validation['train_majority']=metrics(yv,np.tile(majority,(len(yv),1)))
    torch.manual_seed(42)
    model=Encoder().cuda();tok=tokenizer_for('minilm')
    et,ev=encode(model,tok,xt,True),encode(model,tok,xv,True)
    frozen=heads_fit(et,yt);joblib.dump(frozen,OUT/'frozen.joblib')
    validation['frozen']=metrics(yv,probabilities(frozen,ev))
    del model;gc.collect();torch.cuda.empty_cache()
    tokens=tok(xt,padding=True,truncation=False,return_tensors='pt')
    assert tokens['input_ids'].shape[1]<=128
    y=torch.tensor(yt,device='cuda');val_y=torch.tensor(yv)
    positive=np.nansum(yt,axis=0);negative=np.sum(yt==0,axis=0)
    ratio=negative/np.maximum(positive,1)
    weights=torch.tensor(np.clip(ratio if v2 else np.sqrt(ratio),1,10 if v2 else 5),dtype=torch.float32,device='cuda')
    save_json(OUT/'train_support.json',dict(positive=positive.tolist(),negative=negative.tolist(),weights=weights.cpu().tolist(),feature_ids=FEATURES))
    histories={}
    for seed in [42,43,44]:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=Encoder().cuda()
        optimizer=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=1e-5),dict(params=model.head.parameters(),lr=3e-4)],weight_decay=.01)
        name=f'finetune_s{seed}';best=float('inf');best_f1=-1.;stale=0;history=[]
        for epoch in range(1,max_epochs+1):
            model.train();total=0;known_total=0
            for ix in torch.randperm(len(train)).split(16):
                optimizer.zero_grad(set_to_none=True)
                batch_y=y[ix]
                loss=masked_bce(model({k:v[ix].cuda() for k,v in tokens.items()}),batch_y,weights)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                known=int(torch.isfinite(batch_y).sum());total+=loss.item()*known;known_total+=known
            logits=encode(model,tok,xv)
            vl=masked_bce(torch.tensor(logits),val_y).item()
            vf1=metrics(yv,1/(1+np.exp(-np.clip(logits,-40,40))))['macro_f1_eligible']
            history.append(dict(epoch=epoch,train_weighted_bce=total/known_total,validation_bce=vl,validation_macro_f1=vf1))
            print(name,history[-1],flush=True)
            improves=(vf1>best_f1+1e-6 or (abs(vf1-best_f1)<=1e-6 and vl<best-1e-5)) if v2 else vl<best-1e-5
            if improves:
                best=vl;best_f1=vf1;stale=0
                torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},feature_ids=FEATURES,epoch=epoch),OUT/(name+'.pt'))
            else:stale+=1
            if stale>=patience:break
        model.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True)['state_dict'])
        validation[name]=metrics(yv,1/(1+np.exp(-np.clip(encode(model,tok,xv),-40,40))))
        histories[name]=history
        save_json(OUT/'history.json',histories)
        del model,optimizer;gc.collect();torch.cuda.empty_cache()
    family_scores={name:validation[name]['macro_f1_eligible'] for name in ['rules','tfidf','frozen']}
    family_scores['finetune']=float(np.mean([validation[f'finetune_s{s}']['macro_f1_eligible'] for s in [42,43,44]]))
    family=max(family_scores,key=family_scores.get)
    selected='finetune_s42' if family=='finetune' else family
    save_json(OUT/'selected.json',dict(family=family,deployment=selected,validation_family_scores=family_scores,threshold=.5,feature_ids=FEATURES,
        scope='eight supervisor-derived features, short Russian literary fragments, assistant-labelled pilot'))
    save_json(OUT/'validation.json',validation)
    # Final test. No changes to selection after this point.
    test=read_json(DATA/'test.json');xx=[r['text'] for r in test];yy=labels(test)
    results,predictions={},{}
    results['train_majority']=metrics(yy,np.tile(majority,(len(yy),1)))
    predictions['train_majority']=[dict(id=r['id'],scores=majority.tolist()) for r in test]
    for name in ['rules','tfidf','frozen','finetune_s42','finetune_s43','finetune_s44']:
        predictor=Predictor(name);scores=predictor.predict(xx)
        results[name]=metrics(yy,scores)
        predictions[name]=[dict(id=r['id'],scores=p.tolist()) for r,p in zip(test,scores)]
        del predictor;gc.collect();torch.cuda.empty_cache()
    # Old model is a historical reference: features39/40 have different operational semantics.
    from narrative_model import load_model,encode_batches
    from narrative_schema import CORE_IDS
    from profile_pilot import ROOT
    old_name=read_json(ROOT/'models/narrative_selected.json')['name']
    old,tok_old=load_model(old_name,'cuda')
    old_tokens=tok_old(xx,padding=True,truncation=False,return_tensors='pt')
    assert old_tokens['input_ids'].shape[1]<=128
    old_scores=1/(1+np.exp(-np.clip(encode_batches(old,old_tokens,'cuda'),-40,40)))
    old_scores=old_scores[:,[CORE_IDS.index(k) for k in FEATURES]]
    results['old16_reference']=metrics(yy,old_scores)
    predictions['old16_reference']=[dict(id=r['id'],scores=p.tolist()) for r,p in zip(test,old_scores)]
    save_json(OUT/'test.json',results)
    save_json(OUT/'test_predictions.json',predictions)
    save_json(OUT/'run.json',dict(elapsed_seconds=time.time()-started,selected=selected,test_n=len(test),old_model_reference=old_name,
        comparison_caveat='Same held-author test labels for all models, but new annotation policy differs from old training; not a pure architecture comparison.'))
    print('SELECTED',selected,flush=True)
    for name,result in results.items():print(name,result['macro_f1_eligible'],flush=True)


if __name__=='__main__':
    main()
