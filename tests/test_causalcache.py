import random
import unittest
from fractions import Fraction as F

from causalcache.core import (
    Instance, causal_greedy, compile_mask, earliest, feature_greedy,
    intervention_greedy, latest, oracle, pair_interaction, random_instance,
    scenario_family, scenario_objective, structured_instance, swap_refine,
)


class TestExactness(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(42)

    def test_closed_form_matches_recurrence(self):
        for rho in [F(1, 2), F(4, 5), F(1), F(6, 5)]:
            inst = random_instance(self.rng, 4, 4, rho=rho)
            for mask in [(), (0,), (15,), tuple(range(8)), (1, 5, 9, 14),
                         tuple(range(16))]:
                self.assertEqual(inst.final_error(mask),
                                 inst.final_error_closed(mask))

    def test_integer_objective_exact(self):
        for rho in [F(1, 2), F(4, 5), F(9, 10), F(6, 5)]:
            inst = random_instance(self.rng, 4, 4, rho=rho)
            for mask in [(), (3,), tuple(range(8)), (2, 7, 11, 15)]:
                self.assertEqual(
                    inst.objective(mask),
                    inst.objective_from_int(inst.objective_int(mask)))

    def test_intervention_closed_form(self):
        inst = random_instance(self.rng, 4, 4, rho=F(4, 5))
        self.assertEqual(inst.intervention_costs(),
                         inst.intervention_costs_closed())

    def test_no_cache_no_error_all_cache_sum(self):
        inst = random_instance(self.rng, 3, 3, rho=F(4, 5), signed=False)
        self.assertEqual(inst.objective(()), F(0))
        total = tuple(sum(d[c] for d in inst.drifts) for c in range(2))
        self.assertEqual(inst.final_error(tuple(range(9))), total)

    def test_single_cache_suffix_attenuation(self):
        inst = structured_instance(5, 4, F(1, 2), lambda t: F(1, 10))
        # caching block 0: drift scaled by (1/2)^19; block 19: unscaled
        self.assertEqual(inst.final_error([0]), (F(1, 10) * F(1, 2) ** 19,))
        self.assertEqual(inst.final_error([19]), (F(1, 10),))


class TestPosition(unittest.TestCase):
    def test_identical_drift_cache_earliest_when_absorbing(self):
        for rho in [F(1, 2), F(4, 5), F(9, 10)]:
            inst = structured_instance(5, 4, rho, lambda t: F(1, 10))
            mask, _ = oracle(inst, 10)
            self.assertEqual(mask, earliest(10))

    def test_identical_drift_cache_latest_when_amplifying(self):
        inst = structured_instance(5, 4, F(6, 5), lambda t: F(1, 10))
        mask, _ = oracle(inst, 10)
        self.assertEqual(mask, latest(inst, 10))

    def test_rho_one_position_irrelevant(self):
        inst = structured_instance(5, 4, F(1), lambda t: F(1, 10))
        self.assertEqual(inst.objective(earliest(10)),
                         inst.objective(latest(inst, 10)))

    def test_feature_greedy_blind_to_position(self):
        # drift decays across steps: feature greedy caches late blocks,
        # oracle caches early ones (suffix absorbs them)
        inst = structured_instance(6, 3, F(1, 2),
                                   lambda t: F(1, 2) * F(4, 5) ** t)
        self.assertEqual(oracle(inst, 9)[0], earliest(9))
        self.assertNotEqual(feature_greedy(inst, 9), earliest(9))
        self.assertGreater(inst.objective(feature_greedy(inst, 9)),
                           1000 * oracle(inst, 9)[1])


class TestPolicies(unittest.TestCase):
    def test_causal_greedy_optimal_unsigned_census(self):
        rng = random.Random(7)
        for rho in [F(1, 2), F(4, 5), F(9, 10), F(6, 5)]:
            for _ in range(15):
                inst = random_instance(rng, 4, 4, rho=rho, signed=False)
                self.assertEqual(inst.objective(causal_greedy(inst, 8)),
                                 oracle(inst, 8)[1])

    def test_feature_greedy_never_optimal_unsigned_census(self):
        rng = random.Random(7)
        for _ in range(20):
            inst = random_instance(rng, 4, 4, rho=F(4, 5), signed=False)
            self.assertGreater(inst.objective(feature_greedy(inst, 8)),
                               oracle(inst, 8)[1])

    def test_swap_refine_never_worsens(self):
        rng = random.Random(3)
        for _ in range(20):
            inst = random_instance(rng, 4, 4, rho=F(4, 5))
            start = causal_greedy(inst, 8)
            self.assertLessEqual(inst.objective(swap_refine(inst, start)),
                                 inst.objective(start))

    def test_intervention_beats_feature_unsigned(self):
        rng = random.Random(5)
        for _ in range(20):
            inst = random_instance(rng, 4, 4, rho=F(4, 5), signed=False)
            self.assertLess(inst.objective(intervention_greedy(inst, 8)),
                            inst.objective(feature_greedy(inst, 8)))


class TestInteraction(unittest.TestCase):
    def test_unsigned_interactions_superadditive(self):
        rng = random.Random(3)
        for _ in range(10):
            inst = random_instance(rng, 4, 4, signed=False)
            for i in range(16):
                for j in range(i + 1, 16):
                    self.assertGreater(pair_interaction(inst, i, j), 0)

    def test_signed_interactions_both_signs(self):
        rng = random.Random(3)
        signs = set()
        for _ in range(10):
            inst = random_instance(rng, 4, 4, signed=True)
            for i in range(16):
                for j in range(i + 1, 16):
                    v = pair_interaction(inst, i, j)
                    signs.add((v > 0) - (v < 0))
        self.assertEqual(signs, {-1, 1})


class TestKinematics(unittest.TestCase):
    def test_anisotropy_punishes_feature_greedy(self):
        drifts = [(F(1, 2), F(0)) if i % 2 == 0 else (F(0), F(1, 2))
                  for i in range(16)]
        errs = {}
        for kap in [1, 16]:
            inst = Instance(drifts, [F(4, 5)] * 16,
                            ((F(1), F(0)), (F(0), F(kap))))
            errs[kap] = (inst.objective(feature_greedy(inst, 8)),
                         oracle(inst, 8)[1])
        self.assertEqual(errs[1][0], errs[1][1])       # kappa=1: tie, optimal
        self.assertGreater(errs[16][0], 10 * errs[16][1])


class TestTailRisk(unittest.TestCase):
    def test_scenario_objectives_ordered(self):
        rng = random.Random(11)
        scen = scenario_family(rng, 3, 4, 12, rho=F(4, 5), hot_block=0)
        mask = tuple(range(6))
        self.assertLessEqual(scenario_objective(scen, "mean")(mask),
                             scenario_objective(scen, "cvar")(mask))
        self.assertLessEqual(scenario_objective(scen, "cvar")(mask),
                             scenario_objective(scen, "max")(mask))

    def test_tail_compile_avoids_early_hot_block(self):
        # mean compilation caches the early hot block far more often than
        # max (tail-risk) compilation
        counts = {"mean": 0, "max": 0}
        for trial in range(20):
            rng = random.Random(100 + trial)
            cal = scenario_family(rng, 3, 4, 12, rho=F(4, 5), hot_block=0)
            for crit in counts:
                counts[crit] += 0 in compile_mask(cal, 6, crit)
        self.assertGreater(counts["mean"], counts["max"])


class TestBudget(unittest.TestCase):
    def test_oracle_error_monotone_unsigned(self):
        rng = random.Random(21)
        inst = random_instance(rng, 5, 4, rho=F(4, 5), signed=False)
        vals = [oracle(inst, k)[1] for k in range(21)]
        self.assertEqual(vals, sorted(vals))
        self.assertEqual(vals[0], F(0))
        self.assertGreater(vals[-1], 0)


if __name__ == "__main__":
    unittest.main()
