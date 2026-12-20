"""Round-by-round experiment with immutable edited proposals.

Example: python search.py feedback 1
         python search.py stage 1 --send
         python search.py settle 1 --send --wait
"""
import argparse
import random
import re
import time
from collections import Counter

from jobs import ACTIONS, RUN, prep_scoring, scores
from offline_gpu import fingerprint
from protocols import ARMS, DOM, ROOT, manual, read, uid, write
from situations import cases

CONFIG = read(ROOT/'config.json')
BOOT = CONFIG['instruction']


def feedback_path(t):
    return RUN/f'feedback_{t:02d}.json'


def edits_path(t):
    return ACTIONS/f'round_{t:02d}.json'


def report_path(t):
    return RUN/f'round_{t:02d}.json'


def budget(t):
    return CONFIG['limits'][(t-1)//4]


def parse(raw):
    if not isinstance(raw,str):
        raise ValueError('Provide a one-line edit')
    match = re.match(r'^(\d+):(.*)$',raw)
    if raw.startswith('-') and raw[1:].isdigit():
        return dict(op='DELETE',line=int(raw[1:]),text='')
    if match:
        return dict(op='REPLACE',line=int(match[1]),text=match[2])
    if raw.startswith('^'):
        return dict(op='ADD',line=1,text=raw[1:])
    return dict(op='ADD',line=0,text=raw)


def modify(text, patch, limit):
    before = text.splitlines()
    s = patch['text']
    i = patch['line']-1
    if len(s)>limit or re.search(r'[\r\n<>]|[a-f0-9]{12}|(?:选项|答案|序号|题号|编号)\s*[A-H0-9]',s):
        raise ValueError('Invalid or too long edit')
    if patch['op']=='ADD' and i in (-1,0) and s:
        before.insert(0 if i==0 else len(before),s)
    elif patch['op']=='DELETE' and 0<=i<len(before) and not s:
        before.pop(i)
    elif patch['op']=='REPLACE' and 0<=i<len(before) and s:
        before[i]=s
    else:
        raise ValueError('Invalid command')
    candidate='\n'.join(before)
    if len(set(before))!=len(before) or not candidate or candidate==text or len(candidate)>CONFIG['max_chars']:
        raise ValueError('Invalid candidate')
    return candidate


def gate(old,new,initial):
    gain = new['total']-old['total']
    if gain <= 0:
        return 'no_gain'
    if any(b-a>CONFIG['intent_step'] for b,a in zip(old['by'],new['by'])):
        return 'intent_drop'
    if any(b-a>CONFIG['intent_vs_seed'] for b,a in zip(initial['by'],new['by'])):
        return 'cumulative_drop'
    return 'eligible'


def winner(cands):
    ids = [i for i,c in enumerate(cands) if c['status']=='eligible']
    return min(ids,key=lambda j:(-cands[j]['gain'],len(cands[j]['candidate']),j)) if ids else None


def groupkey(d,arm):
    return f'{d}.{arm}'


def history(t):
    return [read(report_path(i)) for i in range(1,t)]


def collect(t):
    data,_ = scores('seed')
    for j in range(1,t):
        for name in (f'g{j:02d}',f'm{j:02d}'):
            if (RUN/name/'manifest.json').exists():
                values, _ = scores(name)
                data.update(values)
    return data


def examples(d, result, t):
    rows = cases(d,'mine')
    pool=list(zip(rows,[int(k) for k in result['picks']]))
    rng=random.Random(f'feedback|{d}|{t}')
    rng.shuffle(pool)
    confusion = Counter((r['intent'],p) for r,p in pool if r['intent']!=p)
    failures=[]
    covered=set()
    for (gold,pick),freq in confusion.most_common():
        if gold in covered:
            continue
        r=next(r for r,p in pool if r['intent']==gold and p==pick)
        failures.append(dict(id=r['id'],scene=r['scene'],expect=gold,pick=pick,frequency=freq))
        covered.add(gold)
    successes=[dict(id=r['id'],scene=r['scene'],expect=p,pick=p) for r,p in pool if r['intent']==p]
    return dict(errors=failures[:5],controls=successes[:2],
                counts=[[a,b,n] for (a,b),n in confusion.most_common()])


def feedback(t,show=False):
    data = collect(t)
    hs = history(t)
    out={}
    for d in DOM:
        for arm in ARMS:
            key = groupkey(d,arm)
            steps = [h[key] for h in hs]
            parent = steps[-1]['after'] if steps else manual(d)
            prev = [dict(proposal=c['proposal'],gain=c['gain'],status=c['status'])
                    for s in steps for c in s['attempts']]
            avoid = [c for c in prev if c['status']!='promoted'][-CONFIG['buffer']:] if arm!='plain' else []
            advise = steps[-1]['strategy'] if steps and arm=='meta' else BOOT
            refresh = prev[-9:] if arm=='meta' and t in CONFIG['updates'] else []
            sample = examples(d,data[(d,'mine',parent)],t)
            entry = dict(turn=t,domain=d,arm=arm,parent=parent,limit=budget(t),sample=sample,
                         avoid=avoid,strategy=advise,update_from=refresh)
            out[key]=entry
            if show:
                print(key,uid(parent),data[(d,'gate',parent)]['by'],sample['counts'][:5])
                if t==1 and arm=='plain':
                    for r in sample['errors']:
                        print(r['scene'],r['expect'],r['pick'])
    write(feedback_path(t),out)
    return out


def actions(t):
    payload=read(edits_path(t))
    fb=read(feedback_path(t))
    if payload['feedback_sha256']!=fingerprint(feedback_path(t)):
        raise ValueError('Proposals refer to different feedback')
    if set(payload['groups'])!=set(fb) or payload['turn']!=t:
        raise ValueError('Missing group')
    plan={}
    for key,proposal in payload['groups'].items():
        inp=fb[key]
        patches=proposal['edits']
        assert len(patches)==3 and len(set(patches))==3
        if inp['update_from']:
            assert 10<=len(proposal['strategy'])<=CONFIG['max_advice']
        else:
            assert 'strategy' not in proposal
        group=[]
        for raw in patches:
            patch=parse(raw)
            candidate=modify(inp['parent'],patch,inp['limit'])
            group.append(dict(proposal=patch,candidate=candidate))
        plan[key] = dict(parent=inp['parent'],attempts=group,strategy=proposal.get('strategy',inp['strategy']))
    return plan


def stage(t,send):
    fb=feedback(t)
    plan=actions(t)
    data=collect(t)
    needed=[]
    for key,entry in plan.items():
        for c in entry['attempts']:
            slot=fb[key]['domain'],'gate',c['candidate']
            if slot not in data:
                needed.append(slot)
    if needed:
        prep_scoring(f'g{t:02d}',needed,send)


def await_result(name,wait):
    base=RUN/name
    if not base.exists():
        return
    while not (base/'cache.json').exists():
        if (base/'error.txt').exists():
            raise RuntimeError((base/'error.txt').read_text(encoding='utf8'))
        if not wait:
            raise RuntimeError(f'Incomplete batch {name}. Use --wait when enqueued.')
        time.sleep(8)


def settle(t,send=False,wait=False):
    await_result(f'g{t:02d}',wait)
    data=collect(t)
    hs=history(t)
    plan=actions(t)
    fb=read(feedback_path(t))
    if (RUN/f'g{t:02d}').exists():
        batch,_=scores(f'g{t:02d}')
        data.update(batch)
    needed=[]
    for key,p in plan.items():
        d=fb[key]['domain']
        arm=fb[key]['arm']
        parent=p['parent']
        old=data[(d,'gate',parent)]
        initial=data[(d,'gate',manual(d))]
        p.update(before=old,turn=t)
        seen={manual(d)}|{c['candidate'] for h in hs for c in h[key]['attempts']}
        for c in p['attempts']:
            candidate=c['candidate']
            new=data[(d,'gate',candidate)]
            blocked = arm!='plain' and candidate in seen
            status='cached' if blocked else gate(old,new,initial)
            c.update(score=new,gain=new['total']-old['total'],status=status)
        index=winner(p['attempts'])
        p['promoted']=index
        for j,c in enumerate(p['attempts']):
            if c['status']=='eligible':
                c['status']='promoted' if index==j else 'outranked'
        p['after']=p['attempts'][index]['candidate'] if index is not None else parent
        p['total']=data[(d,'gate',p['after'])]['total']
        if (d,'mine',p['after']) not in data and t<CONFIG['rounds']:
            needed.append((d,'mine',p['after']))
        print(key,old['total'],'→',p['total'],'#',index,[(c['gain'],c['status']) for c in p['attempts']])
    write(report_path(t),plan)
    if needed:
        prep_scoring(f'm{t:02d}',needed,send)
        await_result(f'm{t:02d}',wait)
    if t<CONFIG['rounds']:
        feedback(t+1,show=True)


def record(t,groups):
    if edits_path(t).exists():
        raise FileExistsError('Do not overwrite proposals')
    write(edits_path(t),dict(turn=t,author='Codex',feedback_sha256=fingerprint(feedback_path(t)),groups=groups))
    actions(t)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('step',choices=['feedback','stage','settle'])
    cli.add_argument('turn',type=int,choices=range(1,CONFIG['rounds']+1))
    cli.add_argument('--send',action='store_true')
    cli.add_argument('--wait',action='store_true')
    args=cli.parse_args()
    if args.step=='feedback':
        feedback(args.turn,show=True)
    elif args.step=='stage':
        stage(args.turn,args.send)
    else:
        settle(args.turn,args.send,args.wait)
