"""Render lightweight, accessible SVG figures directly from results/summary.json."""
from pathlib import Path
from html import escape
import math
from protocols import ROOT,read,DOM,ARMS

C=['#2355AA','#BA5425','#097665']
INK='#172A40'
GRAY='#526478'
GRID='#D8E3EA'
WIDTH=1160
PANEL='#F6F9FC'


class Chart:
    def __init__(self,name,header,subtitle,height):
        self.name=name
        self.height=height
        self.data=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img">',
                   f'<title>{escape(header)}</title><desc>{escape(subtitle)}</desc>',
                   '<style>text{font-family:Inter,Segoe UI,Arial,sans-serif;font-variant-numeric:tabular-nums}</style>']
        self.rect(0,0,WIDTH,height,'#FFFFFF')
        self.rect(0,0,7,height,C[2])
        self.text(40,43,header,25,bold=True)
        self.text(40,73,subtitle,16,GRAY)

    def rect(self,x,y,w,h,fill,r=0):
        self.data.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" rx="{r}"/>')

    def text(self,x,y,s,size=15,color=INK,anchor='start',bold=False):
        self.data.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" '
                         f'text-anchor="{anchor}" font-weight="{650 if bold else 400}">{escape(str(s))}</text>')

    def line(self,x1,y1,x2,y2,color=GRID,width=1,dash=''):
        self.data.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                         f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>')

    def dot(self,x,y,color,r=5):
        self.data.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}" stroke="#FFF" stroke-width="1.8"/>')

    def save(self):
        fp=ROOT/'figures'/f'{self.name}.svg'
        fp.parent.mkdir(parents=True,exist_ok=True)
        fp.write_text('\n'.join(self.data+['</svg>'])+'\n',encoding='utf8')


def evolution(out):
    data=out['training']
    chart=Chart('search','Which edits passed the validation gate?',
       'Three editing strategies · 480 validation scenarios per checkpoint · 150 candidate slots per strategy',485)
    chart.text(42,121,'Correct actions',17,bold=True)
    chart.text(752,121,'Totals after 10 rounds',17,bold=True)
    vals=[x for arm in ARMS for x in data[arm]['curve']]
    ymin=10*(min(vals)//10)-10
    ymax=10*math.ceil(max(vals)/10)+10
    x=lambda t: 80+t*59
    y=lambda n: 402-(n-ymin)/(ymax-ymin)*240
    for v in range(ymin,ymax+1,10 if ymax-ymin<=80 else 20):
        chart.line(x(0),y(v),x(10),y(v))
        chart.text(65,y(v)+5,v,14,GRAY,'end')
    for t in range(11):
        chart.text(x(t),427,t,14,GRAY,'middle')
    chart.text(375,458,'Round',14,GRAY,'middle')
    labels=['Reflection','Rejection buffer','Buffer + meta']
    chart.line(712,105,712,446)
    for j,header in enumerate(['Strategy','Correct','Promoted']):
        chart.text([750,994,1118][j],163,header,14,GRAY,'start' if j==0 else 'end')
    for i,arm in enumerate(ARMS):
        curve=data[arm]['curve']
        for t in range(1,11):
            chart.line(x(t-1),y(curve[t-1]),x(t),y(curve[t]),C[i],3,['','9 4','3 4'][i])
        for t,v in enumerate(curve):
            chart.dot(x(t),y(v),C[i],4)
        yp=202+56*i
        chart.line(750,yp+18,1118,yp+18)
        chart.dot(758,yp-4,C[i])
        chart.text(776,yp,labels[i],15,C[i],bold=True)
        chart.text(994,yp,curve[-1],17,INK,'end',True)
        chart.text(1118,yp,data[arm]['outcomes'].get('promoted',0),17,INK,'end',True)
    chart.rect(747,354,374,82,PANEL,8)
    chart.text(763,385,f"{data['unique']} distinct candidate manuals scored",15,INK,bold=True)
    chart.text(763,411,'Round 0 uses the initial hand-written rules.',14,GRAY)
    chart.save()


def transfer(out):
    data=out['test']
    chart=Chart('transfer','How do the frozen manuals transfer?',
        'Held-out accuracy by domain · 224 scenarios in each domain · 1,120 scenarios overall',505)
    labels=['SQL','Memory','Context','Tool use','Evidence','All domains']
    for j,m in enumerate(['small','big']):
        left=185+j*484
        chart.text(left,120,['Qwen2.5-1.5B-Instruct','Qwen3-4B-Instruct-2507'][j],17,bold=True)
        for val in range(0,101,25):
            xp=left+val*3
            chart.line(xp,155,xp,405)
            chart.text(xp,147,f'{val}%',13,GRAY,'middle')
        chart.text(left+436,147,'Initial → Meta',13,GRAY,'end')
        for i,d in enumerate([*DOM,None]):
            y=182+i*42
            if not j:
                chart.text(42,y+5,labels[i],15,INK,bold=i==5)
            if i==5:
                chart.line(left,365,left+436,365)
            a,b=[100*(data[m][v]['domains'][d]/224 if d else data[m][v]['correct']/1120)
                 for v in ('initial','meta')]
            x1,x2=left+3*a,left+3*b
            chart.line(x1,y,x2,y,'#8195A8',3)
            chart.dot(x1,y,C[0],7)
            chart.dot(x2,y,C[2],5)
            chart.text(left+436,y+5,f'{a:.1f} → {b:.1f}%',15,INK,'end',i==5)
        v=data[m]['meta']['vs_initial']
        chart.text(left,437,f"Δ {100*v['delta']:+.1f} pp   ·   95% CI [{100*v['low']:+.1f}, {100*v['high']:+.1f}]",15,INK,bold=True)
    for i,label in enumerate(['Initial rules','Buffer + meta']):
        chart.dot(49+i*150,472,[C[0],C[2]][i],6)
        chart.text(63+i*150,477,label,14,GRAY)
    chart.text(489,477,'Intervals use 3,000 paired bootstrap draws stratified by domain and intent.',14,GRAY)
    chart.save()


if __name__=='__main__':
    out=read(ROOT/'results'/'summary.json')
    evolution(out)
    transfer(out)
