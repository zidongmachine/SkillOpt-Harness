"""Batch specification, queue submission and verified immutable local results."""
import argparse
import os
from pathlib import Path

import numpy as np
from protocols import DOM, ROOT, manual, read, write
from situations import cases, prompt, freeze
from offline_gpu import enqueue, DEFAULT, fingerprint

RUN = ROOT/'work'/os.environ.get('SKILLOPT_RUN','search')
LEDGER = ROOT/'results'
ACTIONS = ROOT/'edits'


def prepare(name, prompts, model='small', mode='logits', system=DEFAULT, max_new=128, send=False):
    base = RUN/name
    settings = dict(model=model, mode=mode, system=system, max_new=max_new)
    for f,item in [('prompts.json',prompts),('settings.json',settings)]:
        if (base/f).exists():
            if read(base/f) != item:
                raise ValueError(f'Job differs from previous specification: {name}/{f}')
        else:
            write(base/f,item)
    if (base/'error.txt').is_file():
        raise RuntimeError((base/'error.txt').read_text(encoding='utf8'))
    if not (base/'cache.json').exists() and not (base/'enqueued.json').exists() and send:
        destination = enqueue(base, **settings)
        write(base/'enqueued.json',dict(ticket=Path(destination).name))
    print(name,len(prompts),'ready' if (base/'cache.json').exists() else
          'queued' if (base/'enqueued.json').exists() else 'prepared')
    return base


def checked(name):
    base = RUN/name
    settings = read(base/'settings.json')
    if not (base/'cache.json').is_file():
        raise ValueError(f'No completed results: {base}')
    meta = read(base/'cache.json')
    for k in ('mode','system','max_new'):
        assert meta[k] == settings[k]
    assert fingerprint(base/'prompts.json') == meta['prompt_sha256']
    for file,sha in meta['outputs'].items():
        assert fingerprint(base/file) == sha
    if settings['mode'] == 'generate':
        values = read(base/'answers.json')
    else:
        values = np.load(base/'logits.npy',allow_pickle=False)
        assert values.shape == (meta['n'],8) and np.isfinite(values).all()
    assert len(values) == meta['n']
    return values, meta


def prep_scoring(name, blocks, send=False, model='small'):
    asks = []
    manifest = []
    for d,part,rule in dict.fromkeys(blocks):
        rows = cases(d, part)
        manifest.append(dict(domain=d,part=part,rule=rule,start=len(asks),count=len(rows)))
        asks.extend(prompt(d,rule,r) for r in rows)
    path = prepare(name, asks, send=send, model=model)
    write(path/'manifest.json', manifest)
    return path


def decode(rows, logits):
    picks = [r['order'][int(np.argmax(v))] for r,v in zip(rows,logits)]
    correct = [int(r['intent']==p) for r,p in zip(rows,picks)]
    by = [sum(y for r,y in zip(rows,correct) if r['intent']==i) for i in range(8)]
    return dict(by=by,total=sum(by),picks=''.join(str(a) for a in picks))


def scores(name):
    logits,meta = checked(name)
    values = {}
    for x in read(RUN/name/'manifest.json'):
        d,part,rule = x['domain'],x['part'],x['rule']
        rows = cases(d,part)
        values[(d,part,rule)] = decode(rows,logits[x['start']:x['start']+x['count']])
    return values,meta


def seed(send=False):
    digest = freeze()
    write(ROOT/'data'/'manifest.json',digest)
    return prep_scoring('seed',[(d,part,manual(d)) for d in DOM for part in ['mine','gate']],send)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--send',action='store_true')
    args=cli.parse_args()
    seed(args.send)
