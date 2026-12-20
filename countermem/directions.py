"""Post-training gradient directions on real held-out four-visit slots.

The policy sees only the current message and whether this slot is occupied.
An episode return is additive over slots. Interleaving therefore does not
change the exact expected derivative for any slot. No fitting is done here.
"""
import os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '2'

import numpy as np
from .catalog import ROOT, RESULTS, load, save
from .dataset import read
from .engine import LEGAL, payoff_matrix, transition
from .features import features


def select(rows):
    ids = []
    sessions = 0
    for ep in read('test'):
        if ep['mode'] != 'even' or len(ep['events']) != 4*len(ep['keys']):
            continue
        sessions += 1
        for key in range(len(ep['keys'])):
            ids.append([i for k,i in ep['events'] if k == key])
    indices = np.array(ids)
    assert sessions == 204 and indices.shape == (952,4)
    y = np.array([r['action'] for r in rows])[indices]
    return indices, y, sessions


def dynamics(y, config):
    n, h = y.shape
    pay = payoff_matrix(config)
    target = np.zeros(n, dtype=int)
    steps = []
    for t in range(h):
        states = np.arange(1 << t)[:,None]
        actions = np.arange(6)[None,:]
        after = transition(states, actions, t)
        target = transition(target, y[:,t], t)
        match = (after == target[:,None,None]).astype(int)
        reward = pay[y[:,t,None,None],actions,match]/1000.
        steps.append((after, reward))
    return steps


def policy(logits):
    masked = np.where(LEGAL, logits[:,:,None,:], -np.inf)
    p = np.exp(masked - masked.max(-1,keepdims=True))
    return p / p.sum(-1, keepdims=True)


def solve(logits, steps, sessions, gradients=False):
    """Integrate both counterfactual suffixes. Costs are in ordinary reward units."""
    p = policy(logits)
    n,h,_ = logits.shape
    mass = np.ones((n,1))
    visits = []
    for t,(after,_) in enumerate(steps):
        occupied = (np.arange(1 << t) > 0).astype(int)
        prob = p[:,t,occupied]
        visits.append((mass,prob))
        next_mass = np.zeros((n, 2 << t))
        for s, a in np.ndindex(after.shape):
            next_mass[:,after[s,a]] += mass[:,s]*prob[:,s,a]
        mass = next_mass
    assert abs(mass.sum(1)-1).max() < 1.e-12
    v = np.zeros((n,1 << h))
    if gradients:
        # D(s,s') shares future factual actions across the two state histories.
        difference = np.zeros((n,1 << h,1 << h))
        result = {k:np.zeros_like(logits) for k in ('reference','fixed','replan')}
    for t in reversed(range(h)):
        mass, prob = visits[t]
        after, r = steps[t]
        q = r + v[:,after]
        v = (q * prob).sum(-1)
        if not gradients:
            continue
        original = np.arange(1 << t)
        # SKIP leaves the baseline in the same state. It earns zero immediately.
        forced = r + difference[:,after,original[:,None]]
        estimates = {'reference':q, 'fixed':forced, 'replan':q-q[:,:,3:4]}
        for method,adv in estimates.items():
            centered = adv - (adv*prob).sum(-1, keepdims=True)
            result[method][:,t] = (centered * mass[:,:,None] * prob).sum(1)/sessions
        # Every entry covers all factual suffixes, including invalid forced writes.
        d = np.zeros((n,1 << t,1 << t))
        for a in range(6):
            reward_gap = r[:,:,a,None] - r[:,None,:,a]
            later_gap = difference[:,after[:,a,None],after[None,:,a]]
            d += prob[:,:,a,None]*(reward_gap + later_gap)
        difference = d
    value = float(v.sum()/sessions)
    return (value,result) if gradients else value


def diagnostics(grad, reference):
    g = grad.ravel()
    true = reference.ravel()
    denom = np.linalg.norm(true)
    return dict(cosine=float(g @ true / (np.linalg.norm(g)*denom)),
                relative_l2=float(np.linalg.norm(g-true)/denom),
                directional_ratio=float((g @ true)/(true@true)))


def run():
    rows = read('messages')
    config = load(ROOT/'config.json')
    idx, labels, sessions = select(rows)
    steps = dynamics(labels,config)
    features_by_id = features(rows, config, True)['hybrid']
    x = np.concatenate([features_by_id[idx],np.ones((*idx.shape,1))],-1)
    per_seed = []
    for seed in config['seeds']:
        with np.load(ROOT/'models'/f'hybrid_{seed}.npz',allow_pickle=False) as heads:
            for alg in ('fixed','replan'):
                w = heads[alg].astype(np.float64)
                z = x @ w
                value, logit_grads = solve(z, steps, sessions, gradients=True)
                derivatives = {method:x.reshape(-1,x.shape[-1]).T @ g.reshape(-1,6)
                               for method,g in logit_grads.items()}
                true = derivatives['reference']
                errors = []
                for direction in (true,derivatives['fixed']-true,np.random.default_rng(seed).normal(size=w.shape)):
                    direction = direction / np.linalg.norm(direction)
                    speed = x @ direction
                    plus = solve(z+1e-5*speed, steps, sessions)
                    minus = solve(z-1e-5*speed, steps, sessions)
                    errors.append(float(abs((plus-minus)/2e-5-(direction*true).sum())))
                stats = {k:diagnostics(derivatives[k],true) for k in ('fixed','replan')}
                assert max(errors) < 1e-7 and stats['replan']['relative_l2'] < 1e-10
                per_seed.append(dict(seed=seed, checkpoint=alg, expected_return=value,
                                     max_finite_difference_error=max(errors), **stats))
    summary = {method:{metric:float(np.mean([r[method][metric] for r in per_seed]))
                       for metric in per_seed[0][method]} for method in ('fixed','replan')}
    result = dict(sessions=sessions, slots=len(idx), decisions=idx.size, total_checkpoints=len(per_seed),
                  means=summary, runs=per_seed,
                  max_finite_difference_error=max(r['max_finite_difference_error'] for r in per_seed))
    save(RESULTS/'directions.json',result)
    print(summary, 'max difference', result['max_finite_difference_error'])


if __name__ == '__main__':
    run()
