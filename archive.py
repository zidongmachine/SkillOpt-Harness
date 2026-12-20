"""Build a compact publication containing all eight logits per prompt and edit traces."""
import csv
from collections import Counter

import numpy as np
from evaluate import lock, export
from jobs import LEDGER, RUN, checked
from offline_gpu import fingerprint
from protocols import ARMS, KEYS, read, uid, write
from search import CONFIG, edits_path, feedback_path, report_path
import evaluate
import judges


def csv_file(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def bundle():
    """Save no device paths. Keep exact generator bytes for checksum validation."""
    jobs={}
    values={}
    for path in sorted(RUN.glob('*/settings.json')):
        name=path.parent.name
        decoded,meta=checked(name)
        item=dict(meta=meta,settings=read(path))
        if meta['mode']=='generate':
            item['raw']=(path.parent/'answers.json').read_bytes().decode('utf8')
        else:
            values[name]=decoded
        jobs[name]=item
    write(LEDGER/'runtime.json',jobs)
    np.savez_compressed(LEDGER/'scores.npz',**values)
    return dict(batches=len(jobs),prompts=sum(m['meta']['n'] for m in jobs.values()),
                tokens=sum(m['meta']['tokens'] for m in jobs.values()),
                seconds=round(sum(m['meta']['seconds'] for m in jobs.values()),3),
                models=sorted(set(m['meta']['model'] for m in jobs.values())))


def rollup():
    details=[]
    paths=[]
    distinct=set()
    for t in range(1,CONFIG['rounds']+1):
        log=read(report_path(t))
        for key,entry in log.items():
            d,arm=key.split('.')
            for j,c in enumerate(entry['attempts']):
                diff=[b-a for a,b in zip(entry['before']['by'],c['score']['by'])]
                details.append(dict(turn=t,domain=d,arm=arm,slot=j+1,op=c['proposal']['op'],
                     line=c['proposal']['line'],text=c['proposal']['text'],rule_hash=uid(c['candidate']),
                     previous=entry['before']['total'],correct=c['score']['total'],gain=c['gain'],
                     worst_intent=min(diff),status=c['status']))
                distinct.add((d,c['candidate']))
            paths.append(dict(turn=t,domain=d,arm=arm,before=entry['before']['total'],after=entry['total'],
                              chosen=entry['promoted']+1 if entry['promoted'] is not None else '',
                              strategy=entry['strategy']))
    assert len(paths)==150 and len(details)==450
    results={}
    for arm in ARMS:
        arm_paths=[r for r in paths if r['arm']==arm]
        curve=[sum(r['before'] for r in arm_paths if r['turn']==1)]+[
               sum(r['after'] for r in arm_paths if r['turn']==t) for t in range(1,11)]
        summary=dict(curve=curve,outcomes=dict(Counter(r['status'] for r in details if r['arm']==arm)))
        results[arm]=summary
    results.update(unique=len(distinct),rounds=len(paths),slots=len(details))
    return results,details,paths


def training():
    frozen=lock()
    export(frozen)
    for t in range(1,CONFIG['rounds']+1):
        write(LEDGER/'rounds'/f'{t:02d}.json',dict(feedback=read(feedback_path(t)),
              outcome=read(report_path(t)),edits_sha256=fingerprint(edits_path(t))))
    train,details,paths=rollup()
    csv_file(LEDGER/'candidates.csv',details)
    csv_file(LEDGER/'trajectory.csv',paths)
    return train


def release():
    train=training()
    tests,items=evaluate.report()
    calibration,pairs=judges.report()
    csv_file(LEDGER/'predictions.csv',[dict(model=model,**r) for model,v in items.items() for r in v])
    csv_file(LEDGER/'judges.csv',[dict(model=model,id=r['id'],domain=r['domain'],positive=r['positive'],
        negative=r['negative'],positive_first=KEYS[r['pair'][0]],negative_first=KEYS[r['pair'][1]],
        yes_code=KEYS[r['yes_code']],accepted_positive=r['accept'][0],accepted_negative=r['accept'][1])
        for model,v in pairs.items() for r in v])
    csv_file(LEDGER/'transfer.csv',[dict(model=m,version=v,correct=x['correct'],n=x['n'],
        accuracy=round(x['correct']/x['n'],6),**x['domains'],**x['vs_initial'])
        for m,values in tests.items() for v,x in values.items()])
    csv_file(LEDGER/'calibration.csv',[dict(model=m,domain=d,**entry) for m in ('small','big')
        for d,entry in dict(all=calibration[m]['overall'],**calibration[m]['domain']).items()])
    out=dict(training=train,test=tests,judges=calibration,compute=bundle(),
             frozen_sha256=fingerprint(RUN/'locked.json'))
    write(LEDGER/'summary.json',out)
    return out


if __name__=='__main__':
    result=release()
    print(result['training'],result['compute'])
