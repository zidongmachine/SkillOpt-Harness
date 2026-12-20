"""Independent unit and archive tests for the optional CPU-only judge audit."""
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from debias import OUT, build, fit, parse_unlabeled
from judges import judge_inputs


class SecondaryAudit(unittest.TestCase):
    def test_release(self):
        for file,data in build().items():
            with self.subTest(file=file):
                self.assertEqual((OUT/file).read_bytes(),data)

    def test_label_free_predictions_and_constant_position_bias(self):
        prompts=judge_inputs()[:4]
        baseline=np.zeros((4,8),dtype='float32')
        baseline[:2,0]=[2,-2]
        baseline[2:4,0]=[3,-1]
        a=parse_unlabeled(prompts,baseline)[0]
        shifted=baseline.copy()
        shifted[:,0]+=10
        b=parse_unlabeled(prompts,shifted)[0]
        self.assertEqual(a['swap_margin'],b['swap_margin'])
        self.assertEqual(a['item_difference'],b['item_difference'])
        self.assertNotEqual(a['same_choice_only'],b['same_choice_only'])
        self.assertEqual(b['same_choice_only'],0)
        self.assertNotIn('truth',a)

    def test_fit_threshold(self):
        data=[dict(score=x,target=int(x>2)) for x in (0.,1.,3.,5.)]
        cutoff,hits,_=fit(data)
        self.assertEqual((cutoff,hits),(2.,4))
        self.assertEqual(fit(data),fit(data[::-1]))

    def test_unknown_ties_abstain(self):
        row=parse_unlabeled(judge_inputs()[:4],np.zeros((4,8)))[0]
        self.assertEqual(row['swap_margin'],0)
        self.assertEqual(row['item_difference'],0)
        self.assertEqual(row['both_methods_agree'],0)


if __name__=='__main__':
    unittest.main()
