"""Freeze before testing; score both executor families on identical held-out items."""
import argparse
import json
import numpy as np

from jobs import LEDGER, RUN, checked, prep_scoring, prepare, scores
from offline_gpu import fingerprint
from protocols import ARMS, DOM, ROOT, manual, read, write
from search import CONFIG, feedback_path, history
from situations import cases
import judges

VERSIONS=('empty','initial','codex_once','qwen_once','plain','buffer','meta')


def reflection_prompts():
    """Use the same initial mining examples as the first Codex edit."""
    prompts=[]
    first=read(feedback_path(1))
    for d in DOM:
        sample=first[f'{d}.plain']['sample']
        examples='\n'.join(f'{r["scene"]} 期望={DOM[d][r["expect"]][0]} 实际={DOM[d][r["pick"]][0]}'
                           for r in sample['errors']+sample['controls'])
        prompts.append(f'初稿：\n{manual(d)}\n执行反馈：\n{examples}\n'
                       '请从反馈中反思误判边界，独立改写完整业务手册。覆盖八种动作并明确判断顺序，'
                       '保留原动作名称。不要抄例子或输出解释，限350字。仅输出手册正文。')
    return prompts


def editor(send=False):
    return prepare('editor',reflection_prompts(),model='big',mode='generate',
                   system='你是业务操作手册编辑。用简洁的中文给出可执行的判断规则。',
                   max_new=448,send=send)


def lock():
    hs=history(CONFIG['rounds']+1)
    external,meta=checked('editor')
    assert len(external)==len(DOM)
    frozen={}
    for (d,domain),text in zip(DOM.items(),external):
        text=text.strip()
        if not text:
            raise ValueError('Empty editor response')
        frozen[d]=dict(empty='',initial=manual(d),
            codex_once=hs[0][f'{d}.plain']['attempts'][0]['candidate'],
            qwen_once=text,
            **{arm:hs[-1][f'{d}.{arm}']['after'] for arm in ARMS})
        assert tuple(frozen[d])==VERSIONS
    path=RUN/'locked.json'
    if path.exists() and read(path)!=frozen:
        raise ValueError('Frozen manuals changed')
    if not path.exists():
        write(path,frozen)
    return frozen


def export(frozen):
    write(ROOT/'manuals'/'locked.json',frozen)
    for d in DOM:
        path=ROOT/'manuals'/f'{d}.md'
        path.write_text(frozen[d]['meta']+'\n',encoding='utf-8')
        if d in ('sql','context'):
            LEDGER.mkdir(parents=True,exist_ok=True)
            (LEDGER/f'{d}_meta.txt').write_text(frozen[d]['meta']+'\n',encoding='utf-8')


def stage(send=False):
    frozen=lock()
    for model in ('small','big'):
        prep_scoring(f'test_{model}',[(d,'test',s) for d in DOM for s in frozen[d].values()],
                     send=send,model=model)
    judges.stage(send)


def accuracy_matrix(name):
    frozen=read(RUN/'locked.json')
    data,meta=scores(name)
    cells=[]
    for d in DOM:
        rows=cases(d,'test')
        for j,r in enumerate(rows):
            cell=dict(id=r['id'],domain=d,gold=r['intent'],decoy=r['decoy'])
            cell.update({version:int(data[(d,'test',s)]['picks'][j]) for version,s in frozen[d].items()})
            cells.append(cell)
    return cells


def bootstrap(rows,draws=3000):
    """Paired resampling within domain × intent, at the scenario level."""
    strata={}
    for i,r in enumerate(rows):
        strata.setdefault((r['domain'],r['gold']),[]).append(i)
    values=list(strata.values())
    assert {len(s) for s in values}=={28}
    rng=np.random.default_rng(20261220)
    return np.hstack([rng.choice(ix,size=(draws,len(ix)),replace=True) for ix in values])


def paired(rows,resamples,version,reference):
    a=np.array([int(r[version]==r['gold']) for r in rows],dtype='int8')
    b=np.array([int(r[reference]==r['gold']) for r in rows],dtype='int8')
    dif=a-b
    ci=np.percentile(dif[resamples].mean(axis=1),[2.5,97.5])
    return dict(reference=reference,delta=float(dif.mean()),low=float(ci[0]),high=float(ci[1]),
                gained=int((dif==1).sum()),lost=int((dif==-1).sum()))


def summary(rows):
    resamples=bootstrap(rows)
    out={}
    for v in VERSIONS:
        out[v]=dict(n=len(rows),correct=sum(r[v]==r['gold'] for r in rows),
            decoy=sum(r[v]==r['decoy'] for r in rows),
            domains={d:sum(r[v]==r['gold'] for r in rows if r['domain']==d) for d in DOM},
            intents={d:[sum(r[v]==r['gold'] for r in rows if r['domain']==d and r['gold']==i)
                         for i in range(8)] for d in DOM},
            vs_initial=paired(rows,resamples,v,'initial'),
            meta_minus=paired(rows,resamples,'meta',v))
    return out


def report():
    rows={k:accuracy_matrix(f'test_{k}') for k in ('small','big')}
    return {k:summary(r) for k,r in rows.items()},rows


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('step',choices=['editor','lock','test','report'])
    cli.add_argument('--send',action='store_true')
    a=cli.parse_args()
    if a.step=='editor':
        editor(a.send)
    elif a.step=='lock':
        frozen=lock()
        export(frozen)
        print(fingerprint(RUN/'locked.json'))
    elif a.step=='test':
        stage(a.send)
    else:
        print(json.dumps(report()[0],ensure_ascii=False,indent=2))
