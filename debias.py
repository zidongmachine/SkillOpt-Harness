"""CPU-only secondary evaluation of archived A/B logits. No executor or judge reruns."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from judges import judge_inputs, kappa, select_pairs
from protocols import DOM, ROOT, manual, read, uid


RESULTS = ROOT / 'results'
OUT = RESULTS / 'debias'
HEADERS = {f'依据业务手册审核当前建议。\n{manual(d)}\n':d for d in DOM}
ACTIONS = {d:{row[0]:i for i,row in enumerate(table)} for d,table in DOM.items()}
MODELS = ('small','big')
POLICIES = ('canonical_first','canonical_second','same_choice_only',
            'swap_margin','item_difference','both_methods_agree','item_opposites_only')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sign(value):
    return 1 if value>0 else -1 if value<0 else 0


def agree(a,b):
    return a if a==b else 0


def parse_unlabeled(prompts, scores):
    """Build predictions without using row offsets, source order or gold labels.

    Left is the action with the lower protocol index. A positive signed score
    favors left. The label has not been attached when these decisions are made.
    """
    assert scores.shape==(len(prompts),8) and np.isfinite(scores).all()
    groups={}
    for prompt,row in zip(prompts,scores):
        header,rest=prompt.split('记录：',1)
        domain=HEADERS[header]
        scene,*body=rest.splitlines()
        key=uid(f'{domain}/{scene}')
        g=groups.setdefault(key,dict(id=key,domain=domain,pairs={},items={}))
        assert g['domain']==domain
        margin=float(row[0])-float(row[1])
        if body[0]=='哪项建议更符合当前要求？':
            a,b=body[1].removeprefix('A.').split(' B.')
            order=ACTIONS[domain][a],ACTIONS[domain][b]
            assert order not in g['pairs'] and order[0]!=order[1]
            g['pairs'][order]=margin
        else:
            assert body[0].startswith('建议：') and body[1]=='这项建议符合当前要求吗？'
            action=ACTIONS[domain][body[0].removeprefix('建议：')]
            yes_a={'A.符合 B.不符合':True,'A.不符合 B.符合':False}[body[2]]
            assert action not in g['items']
            # The legacy argmax chooses the displayed A on an exact tie.
            g['items'][action]=(margin if yes_a else -margin,
                                int((margin>=0)==yes_a),int(yes_a))
    out=[]
    for key,g in sorted(groups.items()):
        left,right=sorted(g['items'])
        assert set(g['pairs'])=={(left,right),(right,left)}
        d0=g['pairs'][left,right]
        d1=-g['pairs'][right,left]
        s0,a0,y0=g['items'][left]
        s1,a1,y1=g['items'][right]
        assert y0==y1
        p=1 if d0>=0 else -1
        q=1 if d1>0 else -1
        mean=(d0+d1)/2
        diff=s0-s1
        out.append(dict(id=key,domain=g['domain'],left=left,right=right,
                        margin_first=d0,margin_second=d1,aligned_mean=mean,
                        item_left=s0,item_right=s1,item_gap=diff,
                        accept_left=a0,accept_right=a1,yes_a=y0,
                        canonical_first=p,canonical_second=q,same_choice_only=agree(p,q),
                        swap_margin=sign(mean),item_difference=sign(diff),
                        both_methods_agree=agree(sign(mean),sign(diff)),
                        item_opposites_only=sign(a0-a1)))
    return out


def reference():
    """Look up the independent active-intent labels only after blind prediction."""
    labels={}
    for d,r,positive,negative,_ in select_pairs():
        assert r['id'] not in labels and positive==r['intent'] and negative==r['decoy']
        labels[r['id']]=(d,positive,negative)
    return labels


def attach(rows,labels):
    assert set(r['id'] for r in rows)==set(labels)
    out=[]
    for r in rows:
        domain,pos,neg=labels[r['id']]
        assert domain==r['domain'] and sorted([pos,neg])==[r['left'],r['right']]
        out.append(dict(**r,truth=1 if pos==r['left'] else -1))
    return out


def metric(pred,target):
    pred=np.asarray(pred)
    target=np.asarray(target)
    keep=pred!=0
    n=int(keep.sum())
    correct=int(((pred==target)&keep).sum())
    if n:
        observed=pred[keep]==1
        expected=target[keep]==1
        kap=kappa(observed,expected)
    else:
        kap=None
    return dict(n=len(target),answered=n,abstained=len(target)-n,correct=correct,
                accuracy=correct/n if n else None,coverage=n/len(target),kappa=kap)


def pair_summary(rows):
    truth=[r['truth'] for r in rows]
    results={k:metric([r[k] for r in rows],truth) for k in POLICIES}
    results['two_orders_pooled']=metric([r[k] for k in POLICIES[:2] for r in rows],truth+truth)
    return results


def item_summary(pred,truth):
    y=np.asarray(truth,dtype='int8')
    z=np.asarray(pred,dtype='int8')
    tp=int(((z==1)&(y==1)).sum())
    tn=int(((z==0)&(y==0)).sum())
    fp=int(((z==1)&(y==0)).sum())
    fn=int(((z==0)&(y==1)).sum())
    assert tp+fn==tn+fp
    return dict(n=len(y),correct=tp+tn,accuracy=(tp+tn)/len(y),
                balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)),
                kappa=kappa(y,z),tp=tp,tn=tn,fp=fp,fn=fn,
                precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn))


def items(rows):
    """Each unit is a single recommendation, with no pair-level score features."""
    return [dict(id=r['id'],domain=r['domain'],action=r[side],score=r['item_'+side],
                 raw=r['accept_'+side],target=int(r['truth']==sgn),yes_a=r['yes_a'])
            for r in rows for side,sgn in [('left',1),('right',-1)]]


def fit(samples):
    """Maximize balanced training accuracy, then minimize |threshold|, then threshold."""
    values=np.array([r['score'] for r in samples],dtype=np.float64)
    target=np.array([r['target'] for r in samples],dtype=np.int8)
    assert np.isfinite(values).all() and len(values)==2*target.sum()
    distinct=np.unique(values)
    thresholds=np.unique(np.r_[np.nextafter(distinct[0],-np.inf),0.,
                              (distinct[:-1]+distinct[1:])/2,distinct[-1]])
    hits=((values[None,:]>thresholds[:,None])==target[None,:]).sum(axis=1)
    top=np.flatnonzero(hits==hits.max())
    best=min(top,key=lambda j:(abs(thresholds[j]),thresholds[j]))
    return float(thresholds[best]),int(hits[best]),len(thresholds)


def crossfit(rows):
    points=items(rows)
    folds=[]
    for held in DOM:
        train=[r for r in points if r['domain']!=held]
        test=[r for r in points if r['domain']==held]
        train_ids={r['id'] for r in train}
        test_ids={r['id'] for r in test}
        assert not train_ids&test_ids and len(train)==896 and len(test)==224
        assert len(train_ids)==448 and len(test_ids)==112
        assert sum(r['target'] for r in train)==448 and sum(r['target'] for r in test)==112
        threshold,correct,n=fit(train)
        for r in test:
            assert 'calibrated' not in r
            r['threshold']=threshold
            r['calibrated']=int(r['score']>threshold)
        folds.append(dict(held_out=held,train_domains=','.join(d for d in DOM if d!=held),
                          train=len(train),train_positive=448,test=len(test),test_positive=112,
                          train_correct=correct,threshold=threshold,cut_points=n,
                          train_hash=digest('\n'.join(sorted(train_ids)).encode()),
                          test_hash=digest('\n'.join(sorted(test_ids)).encode())))
    assert all('calibrated' in r for r in points)
    return points,folds


def by_section(rows,points):
    pairs={}
    single={}
    for d in ['all',*DOM]:
        subset=[r for r in rows if d=='all' or r['domain']==d]
        section=[r for r in points if d=='all' or r['domain']==d]
        pairs[d]=pair_summary(subset)
        single[d]={k:item_summary([r[k] for r in section],[r['target'] for r in section])
                   for k in ('raw','calibrated')}
    return pairs,single


def verify(rows,points,folds,prompts,logits,legacy):
    # Reorder all rows with a permutation unrelated to either labels or scene IDs.
    perm=np.random.default_rng(20261220).permutation(len(prompts))
    reordered=parse_unlabeled([prompts[i] for i in perm],logits[perm])
    assert reordered==[{k:v for k,v in r.items() if k!='truth'} for r in rows]
    assert Counter((r['domain'],r['truth']) for r in rows)==Counter(
        {(d,v):56 for d in DOM for v in (-1,1)})
    for d in DOM:
        part=[r for r in rows if r['domain']==d]
        assert Counter((r['left'],r['right'],r['truth']) for r in part)==Counter(
            {(i,j,t):2 for i in range(8) for j in range(i+1,8) for t in (-1,1)})
        assert sum(r['yes_a'] for r in part)==56
    # No information in a zero margin. A score-only strategy must abstain.
    null=parse_unlabeled(prompts,np.zeros_like(logits))
    assert all(not r['swap_margin'] and not r['item_difference'] for r in null)
    # Label inversion can change test metrics, never its own fold's threshold or decisions.
    for f in folds:
        held=f['held_out']
        changed=[dict(r,truth=-r['truth']) if r['domain']==held else r for r in rows]
        second,modified=crossfit(changed)
        other=next(m for m in modified if m['held_out']==held)
        assert f==other
        assert [(p['id'],p['action'],p['calibrated']) for p in points if p['domain']==held]==[
            (p['id'],p['action'],p['calibrated']) for p in second if p['domain']==held]
    raw=pair_summary(rows)
    per_item=item_summary([p['raw'] for p in points],[p['target'] for p in points])
    assert raw['two_orders_pooled']['correct']==legacy['wins']
    assert raw['same_choice_only']['abstained']==legacy['unstable']
    assert all(per_item[k]==legacy[k] for k in ('tp','tn','fp','fn','kappa'))
    return dict(canonical_left_positive=280,canonical_right_positive=280,
                shuffled_rows_identical=True,zero_scores_abstain=True,
                no_train_test_case_overlap=True,held_label_inversion_invariant=True,
                raw_counts_match_published=True,raw_pair_ties=sum(
                    r[k]==0 for r in rows for k in ('margin_first','margin_second')),
                raw_item_ties=sum(r['score']==0 for r in points),
                swap_ties=sum(r['aligned_mean']==0 for r in rows),
                item_gap_ties=sum(r['item_gap']==0 for r in rows))


def render_json(x):
    return (json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').replace('\n','\r\n').encode('utf8')


def render_csv(rows):
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode('utf-8-sig')


def build():
    runtime=read(RESULTS/'runtime.json')
    published=read(RESULTS/'summary.json')['judges']
    prompts=judge_inputs()
    sha=digest(render_json(prompts))
    details={}
    checks={'prompt_sha256':sha,'archive_sha256':digest((RESULTS/'scores.npz').read_bytes())}
    all_pairs,all_points,all_folds=[],[],[]
    with np.load(RESULTS/'scores.npz',allow_pickle=False) as arrays:
        # Pass only visible question text and logits to the blind parser.
        unlabeled={}
        for model in MODELS:
            key=f'judge_{model}'
            assert runtime[key]['meta']['prompt_sha256']==sha
            raw=io.BytesIO()
            np.save(raw,arrays[key],allow_pickle=False)
            assert digest(raw.getvalue())==runtime[key]['meta']['outputs']['logits.npy']
            unlabeled[model]=parse_unlabeled(prompts,arrays[key])
        labels=reference()
        for model in MODELS:
            rows=attach(unlabeled[model],labels)
            points,folds=crossfit(rows)
            pairs,single=by_section(rows,points)
            checks[model]=verify(rows,points,folds,prompts,arrays[f'judge_{model}'],published[model]['overall'])
            details[model]=dict(pairs=pairs,items=single)
            all_pairs.extend(dict(model=model,**r) for r in rows)
            all_points.extend(dict(model=model,**p) for p in points)
            all_folds.extend(dict(model=model,**f) for f in folds)
    pair_table=[dict(model=model,domain=d,policy=name,**v) for model in MODELS
                for d,section in details[model]['pairs'].items() for name,v in section.items()]
    point_table=[dict(model=model,domain=d,policy=name,**v) for model in MODELS
                 for d,section in details[model]['items'].items() for name,v in section.items()]
    return {'summary.json':render_json(details),'checks.json':render_json(checks),
            'pair_metrics.csv':render_csv(pair_table),'item_metrics.csv':render_csv(point_table),
            'pairs.csv':render_csv(all_pairs),'items.csv':render_csv(all_points),
            'thresholds.csv':render_csv(all_folds)}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true',help='Verify published files without changing them.')
    args=cli.parse_args()
    if not __debug__:
        raise RuntimeError('Run without Python -O to retain leakage and checksum tests.')
    files=build()
    for name,data in files.items():
        path=OUT/name
        if args.check:
            if path.read_bytes()!=data:
                raise ValueError(f'Archive mismatch: {name}')
        else:
            OUT.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
    for m,values in json.loads(files['summary.json']).items():
        print(m)
        for policy,row in values['pairs']['all'].items():
            print(f"{policy:22} {row['correct']}/{row['answered']} accuracy={row['accuracy']:.4f} coverage={row['coverage']:.4f}")
        for policy,row in values['items']['all'].items():
            print(f"{policy:22} {row['correct']}/{row['n']} accuracy={row['accuracy']:.4f} kappa={row['kappa']:.4f}")
    print('Verified' if args.check else 'Wrote',len(files),'files. Blind-order and held-label checks passed.')


if __name__=='__main__':
    main()
