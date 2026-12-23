"""Benchmarks for causalcache-lab. Run: python3 -m benchmarks.bench
All objectives are exact Fractions; printed errors are sqrt of the exact
squared pose error, ratios are exact-objective ratios square-rooted.
"""
import math
import random
from fractions import Fraction as F

from causalcache.core import (
    Instance, causal_greedy, compile_mask, earliest, feature_greedy,
    intervention_greedy, latest, oracle, pair_interaction, random_instance,
    scenario_family, scenario_objective, structured_instance, swap_refine,
)


def err(inst, mask):
    return math.sqrt(float(inst.objective(mask)))


def ratio(inst, mask, opt_val):
    return math.sqrt(float(inst.objective(mask) / opt_val))


def table1_exactness():
    print("== 1. Exactness: recurrence = closed form = integer objective ==")
    rng = random.Random(42)
    checks = 0
    for rho in [F(1, 2), F(4, 5), F(1), F(6, 5)]:
        for _ in range(10):
            inst = random_instance(rng, 4, 4, rho=rho)
            for _ in range(20):
                mask = tuple(sorted(rng.sample(range(16), rng.randint(0, 16))))
                assert inst.final_error(mask) == inst.final_error_closed(mask)
                assert inst.objective(mask) == inst.objective_from_int(
                    inst.objective_int(mask))
                checks += 1
            assert inst.intervention_costs() == inst.intervention_costs_closed()
    print(f"  {checks} random masks x 4 rho values: 0 mismatches; "
          "intervention closed form exact")


def table2_position():
    print("== 2. Position is everything: identical drift, cache half (N=20) ==")
    for rho in [F(1, 2), F(4, 5), F(9, 10), F(1), F(6, 5)]:
        inst = structured_instance(5, 4, rho, lambda t: F(1, 10))
        om, ov = oracle(inst, 10)
        print(f"  rho={float(rho):.2f}  err earliest={err(inst, earliest(10)):.6f} "
              f"latest={err(inst, latest(inst, 10)):.6f} "
              f"oracle={math.sqrt(float(ov)):.6f} mask={'earliest' if om == earliest(10) else 'latest' if om == latest(inst, 10) else om}")


def table3_policy_census():
    print("== 3. Policy census, unsigned drifts (4x4, K=8, 30 instances/rho) ==")
    print("  err ratio vs oracle: mean / max, #optimal")
    for rho in [F(1, 2), F(4, 5), F(9, 10), F(6, 5)]:
        rng = random.Random(7)
        stats = {p: [] for p in ["feature", "intervention", "causal", "causal+swap"]}
        opt = {p: 0 for p in stats}
        for _ in range(30):
            inst = random_instance(rng, 4, 4, rho=rho, signed=False)
            _, ov = oracle(inst, 8)
            masks = {"feature": feature_greedy(inst, 8),
                     "intervention": intervention_greedy(inst, 8),
                     "causal": causal_greedy(inst, 8)}
            masks["causal+swap"] = swap_refine(inst, masks["causal"])
            for p, m in masks.items():
                stats[p].append(ratio(inst, m, ov))
                opt[p] += inst.objective(m) == ov
        cells = "  ".join(
            f"{p} {sum(v)/len(v):.3f}/{max(v):.3f} ({opt[p]}/30)"
            for p, v in stats.items())
        print(f"  rho={float(rho):.2f}  {cells}")


def table4_interaction_cancellation():
    print("== 4. Pair interactions and signed-drift cancellation ==")
    for signed in [False, True]:
        rng = random.Random(3)
        pos = neg = zero = 0
        for _ in range(20):
            inst = random_instance(rng, 4, 4, rho=F(4, 5), signed=signed)
            for i in range(16):
                for j in range(i + 1, 16):
                    v = pair_interaction(inst, i, j)
                    pos += v > 0
                    neg += v < 0
                    zero += v == 0
        print(f"  signed={signed}: interaction >0: {pos}, <0: {neg}, =0: {zero} "
              f"(of {pos+neg+zero} pairs)")
    # cancellation fragility: signed oracle exploits exact cancellation
    rng = random.Random(17)
    nom, jit, jit_causal = [], [], []
    for _ in range(20):
        inst = random_instance(rng, 4, 4, rho=F(4, 5), signed=True)
        om, ov = oracle(inst, 8)
        nom.append(math.sqrt(float(ov)))
        scen = []
        for _ in range(16):
            drifts = [tuple(x * F(rng.randint(9, 11), 10) for x in d)
                      for d in inst.drifts]
            scen.append(Instance(drifts, inst.rhos, inst.J))
        jit.append(math.sqrt(float(scenario_objective(scen, "mean")(om))))
        cm = swap_refine(inst, causal_greedy(inst, 8))
        jit_causal.append(math.sqrt(float(scenario_objective(scen, "mean")(cm))))
    print(f"  signed oracle nominal err {sum(nom)/len(nom):.5f} -> "
          f"under +-10% drift jitter {sum(jit)/len(jit):.4f} "
          f"(causal+swap mask {sum(jit_causal)/len(jit_causal):.4f})")


def table5_step_decay():
    print("== 5. Drift decay across denoising steps vs suffix absorption ==")
    print("  6 steps x 3 layers, rho=1/2, K=9; drift_t = (1/2)*decay^t")
    for decay in [F(1), F(4, 5), F(3, 5), F(2, 5), F(1, 5)]:
        inst = structured_instance(6, 3, F(1, 2),
                                   lambda t, d=decay: F(1, 2) * d ** t)
        om, ov = oracle(inst, 9)
        fm = feature_greedy(inst, 9)
        print(f"  decay={float(decay):.2f}  oracle mask {om}  "
              f"feature err ratio {ratio(inst, fm, ov):.3f}")


def table6_kinematics():
    print("== 6. Kinematics anisotropy: equal feature drift, J=diag(1,kappa) ==")
    drifts = [(F(1, 2), F(0)) if i % 2 == 0 else (F(0), F(1, 2))
              for i in range(16)]
    for kap in [1, 2, 4, 8, 16]:
        inst = Instance(drifts, [F(4, 5)] * 16,
                        ((F(1), F(0)), (F(0), F(kap))))
        om, ov = oracle(inst, 8)
        print(f"  kappa={kap:2d}  feature err {err(inst, feature_greedy(inst, 8)):.4f} "
              f"oracle err {math.sqrt(float(ov)):.4f} "
              f"ratio {ratio(inst, feature_greedy(inst, 8), ov):.3f} mask {om}")


def table7_tail_risk():
    print("== 7. Tail-risk compilation (3x4, K=6, 12 calibration / 24 test) ==")
    print("  one block spikes x6 in 1/4 of episodes; tail ratio vs robust oracle")
    for hot in [0, 5, 11]:
        for crit in ["mean", "cvar", "max"]:
            rng = random.Random(11)
            ratios, hot_cached = [], 0
            for _ in range(12):
                cal = scenario_family(rng, 3, 4, 12, rho=F(4, 5), hot_block=hot)
                test = scenario_family(rng, 3, 4, 24, rho=F(4, 5), hot_block=hot)
                m = compile_mask(cal, 6, crit)
                hot_cached += hot in m
                maxobj = scenario_objective(test, "max")
                _, ov = oracle(test[0], 6, objective=maxobj)
                ratios.append(math.sqrt(float(maxobj(m) / ov)))
            print(f"  hot block {hot:2d}  compile={crit:4s}  tail ratio "
                  f"{sum(ratios)/len(ratios):.3f} (max {max(ratios):.3f})  "
                  f"hot cached {hot_cached}/12")
    print("  calibration size (hot=11, compile=max):")
    for cal_n in [2, 4, 8, 16, 40]:
        rng = random.Random(13)
        ratios = []
        for _ in range(12):
            cal = scenario_family(rng, 3, 4, cal_n, rho=F(4, 5), hot_block=11)
            test = scenario_family(rng, 3, 4, 24, rho=F(4, 5), hot_block=11)
            m = compile_mask(cal, 6, "max")
            maxobj = scenario_objective(test, "max")
            _, ov = oracle(test[0], 6, objective=maxobj)
            ratios.append(math.sqrt(float(maxobj(m) / ov)))
        print(f"    {cal_n:2d} episodes: tail ratio {sum(ratios)/len(ratios):.3f} "
              f"(max {max(ratios):.3f})")


def table8_budget():
    print("== 8. Reuse budget curve (5x4, rho=4/5, unsigned, 12 instances) ==")
    rng = random.Random(21)
    insts = [random_instance(rng, 5, 4, rho=F(4, 5), signed=False)
             for _ in range(12)]
    for k in [0, 4, 8, 12, 15, 16, 18, 20]:
        def mean_err(fn):
            return sum(math.sqrt(float(fn(i))) for i in insts) / len(insts)
        print(f"  reuse {k:2d}/20 ({k/20:.0%})  oracle err "
              f"{mean_err(lambda i: oracle(i, k)[1]):.4f}  feature "
              f"{mean_err(lambda i: i.objective(feature_greedy(i, k))):.4f}  "
              f"causal+swap "
              f"{mean_err(lambda i: i.objective(swap_refine(i, causal_greedy(i, k)))):.4f}")


if __name__ == "__main__":
    table1_exactness()
    table2_position()
    table3_policy_census()
    table4_interaction_cancellation()
    table5_step_decay()
    table6_kinematics()
    table7_tail_risk()
    table8_budget()
