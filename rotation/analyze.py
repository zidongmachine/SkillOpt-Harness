"""Sensitivity to action position under three fixed handbooks. All thresholds use raw logits."""
import argparse,sys,time,csv,hashlib,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
H=R.parent
sys.path.insert(0,str(H))
from offline_gpu import DEFAULT,Engine,enqueue,fingerprint,savejson
from situations import cases,prompt,DOM
W=H/'work/rotation'
ARMS=('empty','initial','meta')
SHIFTS=(0,2,4,6)
def read(path):return json.loads(path.read_text('utf8'))
def plan():
    manuals=read(H/'manuals/locked.json')
    data=[]
    for a in ARMS:
        for d in DOM:
            for t in cases(d,'test'):
                data.append((a,d,manuals[d][a],t))
    assert len(data)==3360
    return data
def rotated(t,shift):
    order=t['order']
    return dict(t,order=order[shift:]+order[:shift])
def questions(data):
    return [prompt(d,rule,rotated(t,s)) for s in SHIFTS for a,d,rule,t in data]
def train(args):
    data=plan()
    q=questions(data)
    unique=H/'work/search/test_big/prompts.json'
    if not unique.exists():
        old=read(H/'manuals/locked.json')
        first=list(dict.fromkeys((d,k) for d in DOM for k in old[d].values()))
        old_prompts=[prompt(d,rule,t) for d,rule in first for t in cases(d,'test')]
    else:old_prompts=read(unique)
    meta=read(H/'results/runtime.json')['test_big']['meta']
    assert meta['system']==DEFAULT and meta['mode']=='logits'
    serialized=(json.dumps(old_prompts,ensure_ascii=False,indent=2)+'\n').replace('\n','\r\n')
    assert hashlib.sha256(serialized.encode()).hexdigest()==meta['prompt_sha256'] and len(old_prompts)==meta['n']
    with np.load(H/'results/scores.npz') as file:z=file['test_big']
    assert z.shape==(len(old_prompts),8)
    old_ids={s:i for i,s in enumerate(old_prompts)}
    logits=[z[[old_ids[s] for s in q[:len(data)]]]]
    W.mkdir(exist_ok=True,parents=True)
    path=W/'prompts.json'
    if path.exists():assert read(path)==q[len(data):]
    else:savejson(path,q[len(data):])
    if args.queue:
        if not (W/'cache.json').exists() and not (W/'job.json').exists():
            savejson(W/'job.json',Path(enqueue(W,'big','logits',priority=11)).name)
        print('queued',len(q)-len(data))
        while not (W/'cache.json').exists():
            if (W/'error.txt').exists():raise RuntimeError('inference failed')
            time.sleep(8)
    else:Engine(args.model).process(W,mode='logits')
    meta=read(W/'cache.json')
    assert meta['prompt_sha256']==fingerprint(path) and meta['outputs']['logits.npy']==fingerprint(W/'logits.npy')
    raw=np.load(W/'logits.npy').reshape(3,len(data),8)
    full=np.vstack([logits[0][None,:,:],raw])
    np.savez_compressed(R/'scores.npz',logits=full)
    savejson(R/'metadata.json',dict(shifts=SHIFTS,arms=ARMS,meta=meta,locked=fingerprint(H/'manuals/locked.json')))
def analyze():
    data=plan()
    meta=read(R/'metadata.json')
    assert meta['locked']==fingerprint(H/'manuals/locked.json')
    q=questions(data)
    text=json.dumps(q[len(data):],ensure_ascii=False,indent=1)
    assert meta['meta']['prompt_sha256'] in {hashlib.sha256(text.replace('\n',eol).encode()).hexdigest() for eol in ('\n','\r\n')}
    with np.load(R/'scores.npz') as f:raw=f['logits'].astype('float64')
    assert raw.shape==(4,len(data),8)
    # No labels or confirmation of correctness enter the ensemble or the retry decision.
    order=np.array([[rotated(t,s)['order'] for _,_,_,t in data] for s in SHIFTS])
    aligned=np.take_along_axis(raw,order.argsort(-1),axis=2)
    pred=np.take_along_axis(order,raw.argmax(-1)[:,:,None],axis=2).squeeze(-1)
    top=np.sort(raw[0],axis=1)
    gap=top[:,-1]-top[:,-2]
    # Break ties according to the original presentation order.
    score=aligned.mean(axis=0)
    ensemble=np.take_along_axis(order[0],np.take_along_axis(score,order[0],1).argmax(1)[:,None],axis=1).ravel()
    with (H/'results/predictions.csv').open(encoding='utf-8-sig') as f:
        saved={x['id']:x for x in csv.DictReader(f) if x['model']=='big'}
    assert pred[0].tolist()==[int(saved[t['id']][arm]) for arm,_,_,t in data]
    assert np.isfinite(raw).all()
    y=np.array([t['intent'] for a,d,rule,t in data])
    out={}
    for name in ARMS:
        use=np.array([arm==name for arm,_,_,_ in data])
        original=pred[0,use]==y[use]
        rng=np.random.default_rng(520)
        draws=rng.integers(0,use.sum(),size=(3000,use.sum()))
        summary=dict(n=int(use.sum()),single_hits=(pred[:,use]==y[use]).sum(1).tolist(),
            stable=int((pred[:,use]==pred[0,use]).all(0).sum()),variants={})
        for theta in [0.5,1,2,None]:
            retry=gap[use]<theta if theta else np.ones(use.sum(),dtype=bool)
            correct=np.where(retry,ensemble[use],pred[0,use])==y[use]
            diff=correct.astype(float)-original
            low,high=np.percentile(diff[draws].mean(1)*100,[2.5,97.5])
            summary['variants'][str(theta) if theta else 'all']=dict(calls=int(use.sum()+3*retry.sum()),hit=int(correct.sum()),
                gained=int((diff>0).sum()),lost=int((diff<0).sum()),delta=100*diff.mean().item(),low=low.item(),high=high.item())
        out[name]=summary
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--model')
    args=p.parse_args()
    if args.verify:
        assert analyze()==read(R/'summary.json')
        print('Verified action-permutation replay.')
    else:
        train(args)
        out=analyze()
        savejson(R/'summary.json',out)
        print(out)
