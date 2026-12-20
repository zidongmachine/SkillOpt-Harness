"""Blinded meta-evaluation. Every verdict starts with a fresh conversation."""
import argparse
import json
import random
from collections import defaultdict

import numpy as np
from jobs import RUN, checked, prepare
from protocols import DOM, manual
from situations import cases


def select_pairs():
    """Two different scenes per ordered (correct action, stale action) in each domain."""
    for d in DOM:
        strata=defaultdict(list)
        for r in cases(d,'test'):
            strata[(r['intent'],r['decoy'])].append(r)
        assert len(strata)==56 and {len(rows) for rows in strata.values()}=={4}
        rng=random.Random(f'blind-v1|{d}')
        for (positive,negative),bucket in sorted(strata.items()):
            rng.shuffle(bucket)
            for i,r in enumerate(bucket[:2]):
                yield d,r,positive,negative,i


def judge_inputs():
    out=[]
    ids=[]
    for d,r,positive,negative,flip in select_pairs():
        ids.append(r['id'])
        head=f'依据业务手册审核当前建议。\n{manual(d)}\n记录：{r["scene"]}\n'
        labels=[DOM[d][k][0] for k in (positive,negative)]
        for a,b in [labels,labels[::-1]]:
            out.append(head+f'哪项建议更符合当前要求？\nA.{a} B.{b}\n只答字母。')
        options=('A.符合 B.不符合','A.不符合 B.符合')[flip]
        for label in labels:
            out.append(head+f'建议：{label}\n这项建议符合当前要求吗？\n{options}\n只答字母。')
    assert len(set(ids))==560 and len(out)==2240
    return out


def kappa(x,y):
    """Cohen's kappa for two binary vectors."""
    a,b=np.asarray(x,dtype=float).ravel(),np.asarray(y,dtype=float).ravel()
    assert len(a)==len(b) and len(a)
    pa,pb=a.mean(),b.mean()
    pe=pa*pb+(1-pa)*(1-pb)
    return None if pe==1 else float(((a==b).mean()-pe)/(1-pe))


def summarize(rows):
    # pair choices are in displayed order; subtract position to normalize.
    letters=np.array([r['pair'] for r in rows])
    pair=(letters==np.array([0,1]))
    accepts=np.array([r['accept'] for r in rows])
    targets=np.tile([1,0],(len(rows),1))
    tp,fp=map(int,accepts.sum(axis=0))
    fn,tn=len(rows)-tp,len(rows)-fp
    return dict(n=len(rows),wins=int(pair.sum()),orders=int(pair.size),
                pair=float(pair.mean()),correct_first=float(pair[:,0].mean()),
                correct_second=float(pair[:,1].mean()),a_rate=float((letters==0).mean()),
                stable=float((pair[:,0]==pair[:,1]).mean()),
                both_correct=float(pair.all(axis=1).mean()),
                both_wrong=float((~pair).all(axis=1).mean()),
                unstable=int((pair[:,0]!=pair[:,1]).sum()),
                point=float((accepts==targets).mean()),tp=tp,fp=fp,fn=fn,tn=tn,
                precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn),kappa=kappa(accepts,targets))


def decode_judges(name):
    logits,meta=checked(name)
    picks=np.argmax(logits[:,:2],axis=1).reshape(-1,4)
    rows=[]
    for (d,r,gold,wrong,flip),p in zip(select_pairs(),picks):
        rows.append(dict(id=r['id'],domain=d,positive=gold,negative=wrong,
                         pair=p[:2].tolist(),yes_code=flip,
                         accept=(p[2:]==flip).astype(int).tolist()))
    assert len(rows)==560
    return rows


def compare(small,big):
    assert [r['id'] for r in small]==[r['id'] for r in big]
    def inter(key):
        a=np.array([r[key] for r in small])
        b=np.array([r[key] for r in big])
        return dict(agreement=float((a==b).mean()),kappa=kappa(a,b))
    return dict(point=inter('accept'),pair_displayed=inter('pair'))


def report():
    rows={k:decode_judges(f'judge_{k}') for k in ('small','big')}
    result={}
    for model,r in rows.items():
        result[model]=dict(overall=summarize(r),domain={d:summarize([v for v in r if v['domain']==d]) for d in DOM})
    result['inter']=compare(rows['small'],rows['big'])
    return result,rows


def stage(send=False):
    if not (RUN/'locked.json').exists():
        raise RuntimeError('Freeze all manuals before using held-out data.')
    prompts=judge_inputs()
    for m in ('small','big'):
        prepare(f'judge_{m}',prompts,m,send=send)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--send',action='store_true')
    cli.add_argument('--report',action='store_true')
    args=cli.parse_args()
    if args.report:
        print(json.dumps(report()[0],ensure_ascii=False,indent=2))
    else:
        stage(args.send)
