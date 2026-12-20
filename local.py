"""Optional local inference on the exact published prompt sets.

First run replay.py to reconstruct prompts. Weights must already exist on disk.
No published acceptance decisions or source files are changed by re-inference.
"""
import argparse
import shutil
import numpy as np
from protocols import ROOT,read,write
from offline_gpu import Engine,fingerprint


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model',required=True,help='Local Hugging Face checkpoint directory.')
    cli.add_argument('--role',choices=('small','big'),required=True)
    cli.add_argument('--jobs',nargs='*',help='Optional job names from results/runtime.json')
    args=cli.parse_args()
    runtime=read(ROOT/'results'/'runtime.json')
    source=ROOT/'work'/'replay'
    released=np.load(ROOT/'results'/'scores.npz',allow_pickle=False)
    selected=[k for k,v in runtime.items() if v['settings']['model']==args.role and
              (not args.jobs or k in args.jobs)]
    if not selected or (args.jobs and set(selected)!=set(args.jobs)):
        raise ValueError(f'Choose available jobs for role {args.role}')
    for name in selected:
        if not (source/name/'prompts.json').is_file():
            raise FileNotFoundError('Run python replay.py first.')
        if fingerprint(source/name/'prompts.json')!=runtime[name]['meta']['prompt_sha256']:
            raise ValueError(f'Prompt checksum mismatch in {name}')
    engine=Engine(args.model)
    for name in selected:
        dst=ROOT/'work'/'local'/args.role/name
        dst.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name/'prompts.json',dst/'prompts.json')
        cfg=runtime[name]['settings'].copy()
        cfg.pop('model')
        meta=engine.process(dst,**cfg)
        if cfg['mode']=='logits':
            actual=np.load(dst/'logits.npy',allow_pickle=False)
            limit=2 if name.startswith('judge_') else 8
            same=(actual[:,:limit].argmax(1)==released[name][:,:limit].argmax(1))
            print(name,f"prediction agreement {int(same.sum())}/{len(same)}")
            write(dst/'agreement.json',dict(n=len(same),matched=int(same.sum())))
        else:
            same=read(dst/'answers.json')==read(source/name/'answers.json')
            print(name,'exact generation match',same)


if __name__=='__main__':
    main()
