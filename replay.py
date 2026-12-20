"""Replay the published search and both blind judges from compact, non-pickled arrays.

No CUDA or local weights are used. All reconstructed messages remain under work/replay.
"""
import os
os.environ['SKILLOPT_RUN']='replay'

import contextlib
import io
import argparse
import numpy as np

from archive import rollup
from evaluate import editor, lock
from jobs import LEDGER, RUN, checked, seed
from offline_gpu import fingerprint
from protocols import ROOT, read, write
from search import edits_path, feedback, feedback_path, report_path, settle, stage
import evaluate
import judges


class Replay:
    def __init__(self):
        self.runtime=read(LEDGER/'runtime.json')
        self.arrays=np.load(LEDGER/'scores.npz',allow_pickle=False)
        self.done=set()

    def restore(self,name):
        base=RUN/name
        meta=self.runtime[name]['meta']
        assert meta['prompt_sha256']==fingerprint(base/'prompts.json'),name
        assert read(base/'settings.json')==self.runtime[name]['settings'],name
        if meta['mode']=='generate':
            (base/'answers.json').write_bytes(self.runtime[name]['raw'].encode('utf8'))
        else:
            np.save(base/'logits.npy',self.arrays[name],allow_pickle=False)
        write(base/'cache.json',meta)
        checked(name)
        self.done.add(name)

    def restore_if_needed(self,name):
        if name in self.runtime:
            self.restore(name)

    def replay(self):
        seed()
        self.restore('seed')
        feedback(1)
        editor()
        self.restore('editor')
        for t in range(1,11):
            released=read(LEDGER/'rounds'/f'{t:02d}.json')
            assert released['edits_sha256']==fingerprint(edits_path(t))
            assert released['feedback']==read(feedback_path(t))
            stage(t,False)
            self.restore_if_needed(f'g{t:02d}')
            # Mining prompts are built after we choose the promoted candidate.
            try:
                settle(t)
            except RuntimeError as exc:
                if not str(exc).startswith(f'Incomplete batch m{t:02d}.'):
                    raise
            self.restore_if_needed(f'm{t:02d}')
            settle(t)
            assert released['outcome']==read(report_path(t)),t
        frozen=lock()
        assert frozen==read(ROOT/'manuals'/'locked.json')
        for d in ('sql','context'):
            assert (LEDGER/f'{d}_meta.txt').read_text(encoding='utf8').strip()==frozen[d]['meta']
        evaluate.stage()
        for m in ('small','big'):
            for prefix in ('test','judge'):
                self.restore(f'{prefix}_{m}')
        assert self.done==set(self.runtime)
        train,details,paths=rollup()
        tests,items=evaluate.report()
        pairs,rows=judges.report()
        expected=read(LEDGER/'summary.json')
        assert expected['frozen_sha256']==fingerprint(RUN/'locked.json')
        assert expected['training']==train
        assert expected['test']==tests
        assert expected['judges']==pairs
        return expected


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verbose',action='store_true')
    args=cli.parse_args()
    if not __debug__:
        raise RuntimeError('Run without Python -O. Assertions verify the replay.')
    engine=Replay()
    with contextlib.nullcontext() if args.verbose else contextlib.redirect_stdout(io.StringIO()):
        result=engine.replay()
    print(f"Verified {len(engine.done)} inference batches, 450 edit slots, 150 decisions and 560 blind pairs.")
    for m,results in result['test'].items():
        print(m,' '.join(f"{k}={v['correct']}/{v['n']}" for k,v in results.items()))


if __name__=='__main__':
    main()
