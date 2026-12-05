import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'preference'))
from analyze_pickscore_pairs import correctness, outcome_counts, matched_readout_agreement


class PickScoreComparisonTests(unittest.TestCase):
    def test_right_left_orientation_and_ties(self):
        np.testing.assert_array_equal(correctness(np.array([[1,-1],[1,-1],[0,0]]),[1,0,1]),[[1,0],[0,1],[.5,.5]])

    def test_outcomes_partition_and_reverse(self):
        teacher=np.array([1,-1,1,-1,0]);student=np.array([-1,1,1,-1,1]);labels=np.ones(5)
        count=outcome_counts(student,teacher,labels)
        np.testing.assert_array_equal(count,np.eye(5,dtype=bool))
        reverse=outcome_counts(teacher,student,labels)
        np.testing.assert_array_equal(count[:,[1,0,2,3,4]],reverse)

    def test_matched_readout_alignment_and_opposition(self):
        rng=np.random.default_rng(17);x=rng.normal(size=(100,3));ids=np.repeat(np.arange(20),5)
        same=matched_readout_agreement(x,x,ids,draws=100)
        opposite=matched_readout_agreement(x,-x,ids,draws=100)
        np.testing.assert_allclose(same['estimate'],1,atol=1e-12)
        np.testing.assert_allclose(same['ci95'],1,atol=1e-12)
        np.testing.assert_allclose(opposite['estimate'],-1,atol=1e-12)


if __name__=='__main__':unittest.main()
