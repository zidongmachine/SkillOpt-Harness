"""Freeze a small, blind Codex review before scoring. Run from repository root."""
from pathlib import Path
import argparse,csv,json,hashlib,random,collections
ROOT=Path(__file__).resolve().parent
W=ROOT.parent/'work/public'
R=ROOT/'results'
ARM=['short','wide','select']
def read(p):
    return json.loads(p.read_text('utf8'))
def save(path,value):
    if path.exists():
        assert read(path)==value,path
    else:
        path.write_text(json.dumps(value,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
def sample():
    items=read(W/'rows.json')
    chosen=[r['id'] for i in range(10) for r in random.Random(40489+i).sample(
        [t for t in items if t['id'].startswith('L') and t['cluster']==i],12)]
    save(R/'audit_sample.json',dict(arms=ARM,ids=chosen,seed=40489,
        review='Accept equivalent answers. Require every key fact. Accept clear abstention for unknown references. Reject contradictions, unsupported specifics and partial answers.'))
    print(len(chosen),'questions frozen')
def blind():
    items=[r for r in read(W/'rows.json') if r['id'].startswith('L')]
    links=collections.defaultdict(list)
    ids=set(read(R/'audit_sample.json')['ids'])
    for a in ARM:
        for r,ans in zip(items,read(W/(a+'.json'))['ans'],strict=True):
            if r['id'] in ids:
                links[r['id'],ans.strip()].append(a)
    lookup={r['id']:r for r in items}
    seq=sorted(links)
    random.Random(2051).shuffle(seq)
    packet=[];mapping=[]
    for idx,(qid,ans) in enumerate(seq):
        t=lookup[qid]
        packet.append([idx,t['q'],t['ref'],ans])
        mapping.append(dict(id=qid,arms=links[qid,ans],
            digest=hashlib.sha256(json.dumps(packet[-1],ensure_ascii=False).encode('utf8')).hexdigest()))
    save(W/'anonymous.json',packet)
    save(R/'audit_index.json',mapping)
    print(len(packet),'anonymous unique outputs')
def rates(pairs):
    n=len(pairs)
    tp,fp,fn,tn=[pairs.count(t) for t in [(1,1),(1,0),(0,1),(0,0)]]
    assert n==tp+fp+fn+tn
    p=(tp+fp)/n;q=(tp+fn)/n
    chance=p*q+(1-p)*(1-q)
    return dict(n=n,judge_positive=p,codex_positive=q,agreement=(tp+tn)/n,
       kappa=((tp+tn)/n-chance)/(1-chance) if chance<1 else None,
       both_accept=tp,judge_only=fp,codex_only=fn,both_reject=tn)
def verify():
    meta=read(R/'audit_sample.json')
    ids=set(meta['ids'])
    assert len(ids)==120 and meta['arms']==ARM
    with (R/'scores.csv').open(encoding='utf8') as f:
        allrows={(r['id'],r['arm']):int(r['passed']) for r in csv.DictReader(f)}
    index=read(R/'audit_index.json')
    labels=read(R/'audit_labels.json')
    assert len(labels)==len(index)==218
    assert hashlib.sha256(json.dumps(labels,separators=(',',':')).encode()).hexdigest()=='0b69b515cb113dc88511fc2bec582945e5f556bcf8a1168a304d3daeceaa9762'
    if (W/'anonymous.json').exists():
        packet=read(W/'anonymous.json')
        for i,(item,entry) in enumerate(zip(packet,index,strict=True)):
            assert item[0]==i and hashlib.sha256(json.dumps(item,ensure_ascii=False).encode()).hexdigest()==entry['digest']
    scores={};unique=[]
    for row,y in zip(index,labels,strict=True):
        assert y in (0,1)
        for a in row['arms']:
            k=row['id'],a
            assert k not in scores
            scores[k]=(allrows[k],y)
        assert len({scores[row['id'],a] for a in row['arms']})==1
        unique.append(scores[k])
    assert set(scores)=={(i,a) for i in ids for a in ARM}
    assert all(sum(i.startswith('L'+str(c)+'-') for i in ids)==12 for c in range(10))
    report={a:rates([scores[i,a] for i in ids]) for a in ARM}
    report.update(unique=rates(unique),pooled=rates(list(scores.values())))
    save(R/'audit.json',report)
    print(report)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['sample','blind','verify'])
    {'sample':sample,'blind':blind,'verify':verify}[cli.parse_args().stage]()
