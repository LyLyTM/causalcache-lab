"""Exact small-model lab for causal (task-space) cache allocation.

Model (lab-defined, inspired by the CausalCache abstract, arXiv:2612.36088;
only the abstract was read -- this is NOT the authors' system):

* A diffusion policy runs T denoising steps x L layers = N blocks in a fixed
  order (step-major).  A cache mask chooses which blocks reuse a stale
  feature instead of recomputing.
* Error state x (joint-command space, dimension D) evolves block by block:
      recompute block i:  x <- rho_i * x        (fresh block absorbs rho<1
                                                 or amplifies rho>1 the
                                                 incoming perturbation)
      cache block i:      x <- x + d_i          (stale feature injects its
                                                 drift d_i; incoming error
                                                 passes through unchanged)
* End-effector pose error y = J x with a rational kinematics Jacobian J.
  Objective f(mask) = ||y||^2, exact Fraction arithmetic throughout.

Closed form (proved by unrolling, tested against the recurrence):
    x_N = sum_{i cached} d_i * prod_{j>i, j recomputed} rho_j
so a cached block's drift is attenuated only by recomputed blocks AFTER it.
Feature similarity sees only ||d_i||; the task-space cost also sees the
suffix product and the Jacobian direction.  Policies compared under a fixed
reuse budget K: feature greedy, static single-block intervention greedy,
sequential causal greedy, swap (pair) refinement, and the exhaustive oracle.
"""
from fractions import Fraction
from itertools import combinations
from math import gcd
import random

F = Fraction


def vec(*xs):
    return tuple(F(x) for x in xs)


def norm2(v):
    return sum((x * x for x in v), F(0))


def matvec(J, v):
    return tuple(sum((J[r][c] * v[c] for c in range(len(v))), F(0))
                 for r in range(len(J)))


class Instance:
    """drifts: list of D-tuples; rhos: list of Fractions; J: P x D matrix."""

    def __init__(self, drifts, rhos, J, steps=None, layers=None):
        assert len(drifts) == len(rhos) >= 1
        d = len(drifts[0])
        assert all(len(x) == d for x in drifts)
        assert all(len(row) == d for row in J)
        self.drifts = [tuple(F(x) for x in dr) for dr in drifts]
        self.rhos = [F(r) for r in rhos]
        self.J = [tuple(F(x) for x in row) for row in J]
        self.n = len(drifts)
        self.dim = d
        self.steps = steps
        self.layers = layers
        # Integer-scaled objective for fast exhaustive search.  With
        # rho_i = p_i/q_i and X_i = (prod_{j<i} q_j) * L * x_i (L = common
        # drift denominator): recompute X <- p_i X; cache X <- q_i X +
        # (prod_{j<=i} q_j) * (L d_i).  Then ||J x_N||^2 equals
        # objective_int(mask) / scale^2 exactly (tested).
        L = 1
        for d in self.drifts:
            for x in d:
                L = L * x.denominator // gcd(L, x.denominator)
        LJ = 1
        for row in self.J:
            for x in row:
                LJ = LJ * x.denominator // gcd(LJ, x.denominator)
        self._p = [r.numerator for r in self.rhos]
        self._q = [r.denominator for r in self.rhos]
        self._int_drifts = []
        prod = 1
        for i, d in enumerate(self.drifts):
            prod *= self._q[i]
            self._int_drifts.append(tuple(prod * int(x * L) for x in d))
        self._int_J = [tuple(int(x * LJ) for x in row) for row in self.J]
        self._scale = LJ * L * prod

    def objective_int(self, mask):
        cached = set(mask)
        x = [0] * self.dim
        for i in range(self.n):
            if i in cached:
                q = self._q[i]
                d = self._int_drifts[i]
                x = [q * x[c] + d[c] for c in range(self.dim)]
            else:
                p = self._p[i]
                x = [p * v for v in x]
        total = 0
        for row in self._int_J:
            s = sum(row[c] * x[c] for c in range(self.dim))
            total += s * s
        return total

    def objective_from_int(self, val):
        return F(val, self._scale * self._scale)

    # -- error propagation -------------------------------------------------
    def final_error(self, mask):
        """Recurrence simulation. mask: iterable of cached indices."""
        cached = set(mask)
        x = tuple(F(0) for _ in range(self.dim))
        for i in range(self.n):
            if i in cached:
                x = tuple(x[c] + self.drifts[i][c] for c in range(self.dim))
            else:
                x = tuple(self.rhos[i] * x[c] for c in range(self.dim))
        return x

    def final_error_closed(self, mask):
        """Closed form: drift_i scaled by product of rho over recomputed j>i."""
        cached = set(mask)
        # suffix products of rho over recomputed blocks strictly after i
        x = [F(0)] * self.dim
        suffix = F(1)
        for i in range(self.n - 1, -1, -1):
            if i in cached:
                for c in range(self.dim):
                    x[c] += suffix * self.drifts[i][c]
            else:
                suffix *= self.rhos[i]
        return tuple(x)

    def objective(self, mask):
        """Squared end-effector pose error ||J x_N||^2 (exact)."""
        return norm2(matvec(self.J, self.final_error(mask)))

    def suffix_gain(self, i):
        """Attenuation of block i's drift if every later block recomputes."""
        g = F(1)
        for j in range(i + 1, self.n):
            g *= self.rhos[j]
        return g

    # -- scores -------------------------------------------------------------
    def feature_scores(self):
        """What feature similarity sees: ||d_i||^2 (smaller = safer to cache)."""
        return [norm2(d) for d in self.drifts]

    def intervention_costs(self):
        """Single-block intervention: cache only i, recompute everything else."""
        return [self.objective([i]) for i in range(self.n)]

    def intervention_costs_closed(self):
        return [norm2(matvec(self.J, d)) * self.suffix_gain(i) ** 2
                for i, d in enumerate(self.drifts)]


# --------------------------------------------------------------------------
# Policies under a fixed reuse budget K (exactly K cached blocks)
# --------------------------------------------------------------------------

def _smallest(scores, k):
    return tuple(sorted(sorted(range(len(scores)),
                               key=lambda i: (scores[i], i))[:k]))


def feature_greedy(inst, k):
    return _smallest(inst.feature_scores(), k)


def intervention_greedy(inst, k):
    return _smallest(inst.intervention_costs(), k)


def causal_greedy(inst, k, objective=None):
    """Sequentially add the cache whose exact marginal cost is smallest."""
    obj = objective or inst.objective_int
    chosen = []
    for _ in range(k):
        best = min((i for i in range(inst.n) if i not in chosen),
                   key=lambda i: (obj(chosen + [i]), i))
        chosen.append(best)
    return tuple(sorted(chosen))


def swap_refine(inst, mask, objective=None):
    """Conditional pair refinement: swap one cached for one uncached block
    while any swap strictly improves the exact objective."""
    obj = objective or inst.objective_int
    cur = set(mask)
    cur_val = obj(sorted(cur))
    improved = True
    while improved:
        improved = False
        for out in sorted(cur):
            for inn in range(inst.n):
                if inn in cur:
                    continue
                cand = (cur - {out}) | {inn}
                val = obj(sorted(cand))
                if val < cur_val:
                    cur, cur_val, improved = cand, val, True
                    break
            if improved:
                break
    return tuple(sorted(cur))


def oracle(inst, k, objective=None):
    obj = objective or inst.objective_int
    best_mask, best_val = None, None
    for mask in combinations(range(inst.n), k):
        val = obj(mask)
        if best_val is None or val < best_val:
            best_mask, best_val = mask, val
    if objective is None:
        best_val = inst.objective_from_int(best_val)
    return best_mask, best_val


def earliest(k):
    return tuple(range(k))


def latest(inst, k):
    return tuple(range(inst.n - k, inst.n))


def stride(inst, k):
    if k == 0:
        return ()
    return tuple(sorted({(i * inst.n) // k for i in range(k)}))


# --------------------------------------------------------------------------
# Interaction between two cached blocks
# --------------------------------------------------------------------------

def pair_interaction(inst, i, j):
    """I = f({i,j}) - f({i}) - f({j}) + f(empty).
    I > 0: superadditive (caching both worse than sum of singles);
    I < 0: subadditive (partial cancellation / shared attenuation)."""
    f = lambda m: inst.objective_from_int(inst.objective_int(m))
    return f([i, j]) - f([i]) - f([j]) + f([])


# --------------------------------------------------------------------------
# Scenarios: tail-risk compilation over calibration episodes
# --------------------------------------------------------------------------

def scenario_objective(instances, criterion="max", q=F(4, 5)):
    """Return objective(mask) aggregating per-scenario squared pose error.
    criterion: 'mean', 'max', or 'cvar' (mean of worst ceil((1-q)*M))."""
    def obj(mask):
        # exact integer-scaled values; common scale in scenario families
        vals = sorted((inst.objective_from_int(inst.objective_int(mask))
                       for inst in instances), reverse=True)
        if criterion == "mean":
            return sum(vals, F(0)) / len(vals)
        if criterion == "max":
            return vals[0]
        if criterion == "cvar":
            m = max(1, -(-len(vals) * (1 - q) // 1))  # ceil
            m = int(m)
            return sum(vals[:m], F(0)) / m
        raise ValueError(criterion)
    return obj


def compile_scores(instances, criterion="max", q=F(4, 5)):
    """Static per-block score compiled from calibration scenarios:
    aggregate single-block intervention costs across episodes."""
    per_block = [[inst.intervention_costs()[i] for inst in instances]
                 for i in range(instances[0].n)]
    scores = []
    for vals in per_block:
        vals = sorted(vals, reverse=True)
        if criterion == "mean":
            scores.append(sum(vals, F(0)) / len(vals))
        elif criterion == "max":
            scores.append(vals[0])
        elif criterion == "cvar":
            m = int(max(1, -(-len(vals) * (1 - q) // 1)))
            scores.append(sum(vals[:m], F(0)) / m)
        else:
            raise ValueError(criterion)
    return scores


def compile_mask(instances, k, criterion="max"):
    return _smallest(compile_scores(instances, criterion), k)


# --------------------------------------------------------------------------
# Instance generators (seeded, rational)
# --------------------------------------------------------------------------

def random_instance(rng, steps, layers, rho=F(1, 2), dim=2,
                    drift_lo=1, drift_hi=9, denom=10, J=None, signed=True):
    n = steps * layers
    drifts = []
    for _ in range(n):
        d = []
        for _ in range(dim):
            v = F(rng.randint(drift_lo, drift_hi), denom)
            if signed and rng.random() < 0.5:
                v = -v
            d.append(v)
        drifts.append(tuple(d))
    if J is None:
        J = tuple(tuple(F(1) if r == c else F(0) for c in range(dim))
                  for r in range(dim))
    return Instance(drifts, [rho] * n, J, steps=steps, layers=layers)


def structured_instance(steps, layers, rho, drift_of_step, dim=1, J=None):
    """Drift magnitude depends only on denoising step (same every layer)."""
    drifts = []
    for t in range(steps):
        for _ in range(layers):
            drifts.append(tuple(F(drift_of_step(t)) for _ in range(dim)))
    n = steps * layers
    if J is None:
        J = tuple(tuple(F(1) if r == c else F(0) for c in range(dim))
                  for r in range(dim))
    return Instance(drifts, [F(rho)] * n, J, steps=steps, layers=layers)


def scenario_family(rng, steps, layers, count, rho=F(1, 2), dim=2,
                    hot_block=None, hot_prob=F(1, 4), hot_mult=6, J=None, signed=False):
    """Calibration episodes: base drifts, but with prob. hot_prob one block
    (fixed hot_block, or random) spikes by hot_mult -- a rare large drift
    that mean-based compilation can miss and tail-risk compilation catches."""
    base = random_instance(rng, steps, layers, rho=rho, dim=dim, J=J, signed=signed)
    out = []
    for _ in range(count):
        drifts = list(base.drifts)
        if rng.random() < float(hot_prob):
            i = hot_block if hot_block is not None else rng.randrange(base.n)
            drifts[i] = tuple(hot_mult * x for x in drifts[i])
        # small per-episode jitter on every block
        drifts = [tuple(x * F(rng.randint(8, 12), 10) for x in d)
                  for d in drifts]
        out.append(Instance(drifts, base.rhos, base.J,
                            steps=steps, layers=layers))
    return out
