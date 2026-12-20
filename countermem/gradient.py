"""Enumerate a three-turn ADD → UPDATE → READ example with exact gradient checks."""
from functools import lru_cache
import numpy as np
from .catalog import ROOT, RESULTS, load, save
from .reference import apply, legal, payment

# Separate logits for each time and occupancy state. This example is independent
# of all fitted weights, and its purpose is to check the estimators.
LOGITS = np.array([
    [[1.,0.,-1.,0.,-.4,0.], [0.,0.,0.,0.,0.,0.]],
    [[2.,0.,-1.,0.,-.4,0.], [0.,1.5,-1.,0.,-.4,0.]],
    [[0.,0.,-1.,0.,2.,0.], [0.,0.,-1.,0.,2.,0.]]
])
LABELS = (0, 1, 4)
GOALS = (frozenset({1}), frozenset({2}), frozenset({2}))


def distributions(logits):
    mask = np.array([[legal(state, a) for a in range(6)] for state in (0, 1)])
    weights = np.exp(logits) * mask
    return weights / weights.sum(-1, keepdims=True)


def advance(config, step, old, a):
    after = apply(old, int(a), step+1)
    return after, payment(config, LABELS[step], int(a), after == GOALS[step]) / 1000.


def exact(config, logits, calculate=True):
    p = distributions(logits)
    horizon = len(p)

    @lru_cache(None)
    def value(t, state):
        if t == horizon:
            return 0.
        score = 0.
        for a, prob in enumerate(p[t, int(bool(state))]):
            if prob:
                new, r = advance(config, t, state, a)
                score += prob * (r + value(t+1, new))
        return score

    start = value(0, frozenset())
    if not calculate:
        return start
    gradients = {name: np.zeros_like(logits) for name in ('rtg','fixed','replan')}
    leaves = []

    def visit(prefix, mass, state):
        t = len(prefix)
        if t < horizon:
            for a, prob in enumerate(p[t, int(bool(state))]):
                if prob:
                    new, r = advance(config, t, state, a)
                    visit(prefix+[(state,a,r)], mass * prob, new)
            return
        leaves.append(mass)
        for step, (old,a,_) in enumerate(prefix):
            ret = sum(point[2] for point in prefix[step:])
            occupied = int(bool(old))
            score = np.eye(6)[a] - p[step, occupied]
            # The skip baseline has zero immediate reward. A fixed suffix is
            # re-executed as observed. A replanned suffix is integrated exactly.
            q = old
            fixed = 0.
            for j in range(step+1, horizon):
                q, r = advance(config, j, q, prefix[j][1])
                fixed += r
            for name, baseline in [('rtg', 0.), ('fixed', fixed), ('replan', value(step+1, old))]:
                gradients[name][step, occupied] += mass * score * (ret - baseline)
    visit([], 1., frozenset())
    assert abs(sum(leaves)-1.) < 1e-12
    return start, gradients, len(leaves)


def audit():
    config = load(ROOT/'config.json')
    objective, grads, paths = exact(config, LOGITS)
    numerical = np.empty_like(LOGITS)
    for coord in np.ndindex(LOGITS.shape):
        move = np.zeros_like(LOGITS)
        move[coord] = 1e-5
        numerical[coord] = (exact(config, LOGITS+move, False) - exact(config, LOGITS-move, False)) / 2e-5
    reference = grads['rtg']
    report = dict(objective=objective, paths=paths, finite_difference_max=float(abs(reference - numerical).max()))
    for key in ('fixed','replan'):
        report[key+'_relative_l2'] = float(np.linalg.norm(grads[key]-reference) / np.linalg.norm(reference))
    assert report['finite_difference_max'] < 1.e-8
    assert report['replan_relative_l2'] < 1.e-12 and report['fixed_relative_l2'] > .01
    save(RESULTS/'gradient.json', report)
    print(report)


if __name__ == '__main__':
    audit()
