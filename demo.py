"""Inspect a logged patch and a held-out prediction without model weights."""
from protocols import ROOT,DOM,ARMS,KEYS,read
import argparse
import csv


def inspect(d,arm,model,turn=0,index=0):
    logs=[]
    for t in range(1,11):
        item=read(ROOT/'results'/'rounds'/f'{t:02d}.json')['outcome'][f'{d}.{arm}']
        if t==turn or (not turn and item['promoted'] is not None):
            logs.append(item)
    if not logs:
        logs.append(read(ROOT/'results'/'rounds'/'01.json')['outcome'][f'{d}.{arm}'])
    log=logs[0]
    print(f"{d} · {arm} · 第 {log['turn']} 轮 · 验收 {log['before']['total']} → {log['total']} / 96")
    for a in log['attempts']:
        p=a['proposal']
        print(f"{a['gain']:+d}  {a['status']:<17}  {p['op']} {p['line']}  {p['text']}")
    with (ROOT/'results'/'predictions.csv').open(encoding='utf-8-sig',newline='') as fp:
        rows=[r for r in csv.DictReader(fp) if r['domain']==d and r['model']==model]
    cases={r['id']:r for r in read(ROOT/'data'/'cases.json')}
    print(f"\n冻结后测试 · {model} · 初始 {sum(r['initial']==r['gold'] for r in rows)} / 224"
          f" · {arm} {sum(r[arm]==r['gold'] for r in rows)} / 224")
    r=rows[index]
    case=cases[r['id']]
    print(f"\n{r['id']}  {case['scene']}")
    print(' '.join(f'{k}.{DOM[d][i][0]}' for k,i in zip(KEYS,case['order'])))
    for key in ('initial',arm,'gold'):
        action=int(r[key])
        print(f"{key:<8}  {KEYS[case['order'].index(action)]}  {DOM[d][action][0]}")
    print('\n冻结手册\n'+read(ROOT/'manuals'/'locked.json')[d][arm])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--domain',choices=list(DOM),default='sql')
    cli.add_argument('--arm',choices=list(ARMS),default='meta')
    cli.add_argument('--model',choices=('small','big'),default='big')
    cli.add_argument('--turn',type=int,choices=range(11),default=0,help='0 selects first promotion.')
    cli.add_argument('--index',type=int,default=0,help='Zero-based held-out case number, 0–223.')
    a=cli.parse_args()
    if not 0<=a.index<224:
        cli.error('Use --index 0 to 223')
    inspect(a.domain,a.arm,a.model,a.turn,a.index)
