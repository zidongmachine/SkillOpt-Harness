"""No model weights or network access required."""
import unittest
from collections import Counter
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate import bootstrap, paired
from jobs import LEDGER, decode
from protocols import ROOT, DOM, manual, read
from search import CONFIG, budget, gate, modify, parse, winner
from situations import SPLITS, cases, freeze, prompt
import judges


class Cases(unittest.TestCase):
    def test_frozen(self):
        self.assertEqual(freeze(),read(ROOT/'data'/'manifest.json'))
        rows=read(ROOT/'data'/'cases.json')
        self.assertEqual(len(rows),2240)
        for d in DOM:
            for split,(count,*_) in SPLITS.items():
                values=cases(d,split)
                self.assertEqual(len(values),8*count)
                self.assertEqual(set(Counter(r['intent'] for r in values).values()),{count})
                self.assertEqual(set(Counter(r['order'].index(r['intent']) for r in values).values()),{count})
                for r in values:
                    self.assertEqual(set(r['order']),set(range(8)))
                    self.assertNotEqual(r['intent'],r['decoy'])
                    self.assertNotIn(r['id'],prompt(d,manual(d),r))

    def test_distinct_vocabulary(self):
        pools=[]
        for split,(_,start,n,names,forms) in SPLITS.items():
            facts={row[i] for d in DOM for row in DOM[d] for i in range(start,start+n)}
            for prior in pools:
                self.assertFalse(prior & facts)
                self.assertFalse(prior & set(names))
                self.assertFalse(prior & set(forms))
            pools.append(facts | set(names) | set(forms))

    def test_decode_through_shuffled_actions(self):
        rows=cases('memory','mine')
        expected=np.zeros((len(rows),8))
        for i,r in enumerate(rows):
            expected[i,r['order'].index(r['intent'])]=10
        result=decode(rows,expected)
        self.assertEqual(result['by'],[16]*8)
        self.assertEqual(result['total'],128)


class Editing(unittest.TestCase):
    def test_atomic_operations(self):
        self.assertEqual(modify('甲',parse('乙'),8),'甲\n乙')
        self.assertEqual(modify('甲',parse('^乙'),8),'乙\n甲')
        self.assertEqual(modify('甲\n乙',parse('1:丙'),8),'丙\n乙')
        self.assertEqual(modify('甲\n乙',parse('-2'),8),'甲')
        for invalid in ['甲','^甲','1:甲','2:甲','-1','答案B','编号3','乙\n丙','甲乙丙丁戊己庚辛壬']:
            with self.subTest(edit=invalid),self.assertRaises(ValueError):
                modify('甲',parse(invalid),8)

    def test_regression_bound(self):
        def score(a,b):
            return dict(total=a+b,by=[a,b]+[0]*6)
        seed=score(6,3)
        self.assertEqual(gate(seed,score(6,3),seed),'no_gain')
        self.assertEqual(gate(seed,score(4,6),seed),'intent_drop')
        self.assertEqual(gate(score(4,7),score(3,9),seed),'cumulative_drop')
        self.assertEqual(gate(seed,score(5,5),seed),'eligible')

    def test_selection(self):
        def candidate(gain,count,status='eligible'):
            return dict(gain=gain,candidate='甲'*count,status=status)
        self.assertIsNone(winner([candidate(5,3,'intent_drop')]))
        self.assertEqual(winner([candidate(3,4),candidate(3,3),candidate(2,1)]),1)
        self.assertEqual(winner([candidate(1,1)]*3),0)

    def test_published_log_if_present(self):
        if not (LEDGER/'rounds').exists():
            self.skipTest('Awaiting released log')
        n=0
        for t in range(1,11):
            log=read(LEDGER/'rounds'/f'{t:02d}.json')
            for key,entry in log['outcome'].items():
                fb=log['feedback'][key]
                self.assertEqual(bool(fb['update_from']),key.endswith('.meta') and t in CONFIG['updates'])
                if key.endswith('.plain'):
                    self.assertFalse(fb['avoid'])
                for c in entry['attempts']:
                    n+=1
                    self.assertEqual(modify(fb['parent'],c['proposal'],budget(t)),c['candidate'])
                    if c['status']=='promoted':
                        self.assertGreater(c['gain'],0)
                        self.assertEqual(c['candidate'],entry['after'])
                        self.assertLessEqual(max(a-b for a,b in zip(entry['before']['by'],c['score']['by'])),1)
        self.assertEqual(n,450)


class Calibration(unittest.TestCase):
    def test_balanced_pairs(self):
        pairs=list(judges.select_pairs())
        self.assertEqual(len(pairs),560)
        self.assertEqual(Counter(v[-1] for v in pairs),{0:280,1:280})
        self.assertEqual(len({r['id'] for _,r,*_ in pairs}),560)
        prompts=judges.judge_inputs()
        self.assertEqual(len(prompts),2240)
        self.assertFalse(any(k in s for s in prompts for k in ['positive','negative','gold','正确答案']))

    def test_swap(self):
        r=judges.summarize([dict(pair=[0,1],accept=[1,0])]*2)
        self.assertEqual((r['pair'],r['both_correct'],r['stable'],r['kappa']),(1,1,1,1))
        r=judges.summarize([dict(pair=[0,0],accept=[1,1])])
        self.assertEqual((r['pair'],r['stable'],r['point'],r['kappa']),(.5,0,.5,0))
        self.assertEqual(judges.kappa([0,1],[1,0]),-1)
        self.assertIsNone(judges.kappa([0,0],[0,0]))

    def test_paired_calculation(self):
        rows=[dict(domain='sql',gold=0,initial=1,meta=0)]*28
        out=paired(rows,bootstrap(rows,100),'meta','initial')
        self.assertEqual([out[k] for k in ('low','high','gained','lost')],[1.,1.,28,0])


if __name__=='__main__':
    unittest.main()
