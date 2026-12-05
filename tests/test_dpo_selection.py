import unittest

from synthetic.dpo_large import select_candidate


class DPOSelectionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {'beta_dpo': 1, 'lr': .0001, 'preference_validation': {'expected_noisy_nll': .4},
             'validation': {'teacher_error': .1, 'utility_error': .6, 'preservation_error': .03}},
            {'beta_dpo': 10, 'lr': .0001, 'preference_validation': {'expected_noisy_nll': .5},
             'validation': {'teacher_error': .4, 'utility_error': .3, 'preservation_error': .005}},
            {'beta_dpo': 100, 'lr': .0001, 'preference_validation': {'expected_noisy_nll': .6},
             'validation': {'teacher_error': .5, 'utility_error': .2, 'preservation_error': .004}},
        ]

    def test_native_and_goal_selectors_use_their_declared_validation_objectives(self):
        self.assertEqual(select_candidate(self.rows)[0]['beta_dpo'], 1)
        self.assertEqual(select_candidate(self.rows, .01)[0]['beta_dpo'], 10)
        self.assertEqual(select_candidate(self.rows, .01, 'utility_error')[0]['beta_dpo'], 100)
        # Test outcomes cannot alter selection, even if an infeasible model is best.
        for row in self.rows:
            row['metrics'] = {'normalized_teacher_error': 0 if row['beta_dpo'] == 1 else 1000}
        self.assertEqual(select_candidate(self.rows, .01)[0]['beta_dpo'], 10)

    def test_infeasibility_and_ties_are_explicit_and_deterministic(self):
        chosen, feasible = select_candidate(self.rows, .001)
        self.assertFalse(feasible)
        self.assertEqual(chosen['beta_dpo'], 100)
        tied = dict(self.rows[1], beta_dpo=2)
        self.assertEqual(select_candidate([self.rows[1], tied], .01)[0]['beta_dpo'], 2)


if __name__ == '__main__':
    unittest.main()
