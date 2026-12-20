"""Secondary experiment. The training entry point reads no test episodes."""
import argparse
import numpy as np
import torch
from .catalog import ROOT, RESULTS, digest, encoded, load, save
from .dataset import read
from .engine import group, payoff_matrix
from .features import features
from .train import HEADS, fingerprints, log_policy, make_schedule, optimize

PLAN = ROOT/'calibration.json'
PROTOCOL_HASH = '2b90ad54e31f836e3e6149134dbb2dcf34296e26ffe9f9c972f2686bffef7305'
REPORT = RESULTS/'calibration'
CHECKPOINTS = HEADS/'calibration'
LOCK = REPORT/'selection.json'


def matrix(original, candidate):
    scale = candidate['lex_scale']
    if not scale:
        return original[:, -6:].contiguous()
    x = original.clone()
    x[:, :-6] *= scale
    return x


def prior(x):
    weight = torch.zeros((x.shape[1] + 1, 6))
    weight[-7:-1] = torch.eye(6)
    return weight


def penalty(config, option, base):
    def regularizer(weight, x, logp, before):
        residual = weight - base
        reg = config['ridge_score_and_bias'] * residual[-7:].square().sum()
        reg += config['ridge_lexical'] * residual[:-7].square().sum()
        if option['kl']:
            frozen = log_policy(x, base)
            kl = (frozen.exp() * (frozen-logp)).sum(-1)
            # Average KL over visited states, preserving the rollout grouping.
            occ = torch.from_numpy((before != 0).astype(np.float32))
            filled = occ.reshape(len(x), -1, x.shape[1]).mean(1)
            reg += option['kl'] * ((1-filled)*kl[:,:,0] + filled*kl[:,:,1]).mean()
        return reg
    return regularizer


def train(replace=False):
    assert digest(PLAN.read_bytes()) == PROTOCOL_HASH
    if LOCK.exists() and not replace:
        raise RuntimeError('A selection is already locked. Use --replace to retrain in a separate copy.')
    torch.set_num_threads(2)
    conf, plan = load(ROOT/'config.json'), load(PLAN)
    rows = read('messages')
    pay = payoff_matrix(conf)
    raw = torch.from_numpy(features(rows, conf, True)['hybrid'])
    groups = {s:group(rows, read(s), conf) for s in ('train','dev')}
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    names = list(plan['candidates'])
    paths = {}
    aggregate = {alg:{name:0 for name in names} for alg in plan['algorithms']}
    for name, option in plan['candidates'].items():
        x = matrix(raw, option)
        base = prior(x)
        regularizer = penalty(plan, option, base)
        for seed in conf['seeds']:
            orders = [make_schedule(groups['train'], seed, conf, w) for w in (True, False)]
            schedule = digest(encoded([[[(k, idx.tolist()) for k,idx in epoch] for epoch in order] for order in orders]))
            assert schedule == load(RESULTS/'training'/f'hybrid_{seed}.json')['schedule_sha256']
            report, state = {}, {}
            warm = base
            for alg in ['warm'] + plan['algorithms']:
                model, log = optimize(alg, warm, groups['train'], groups['dev'], x, orders[int(alg!='warm')],
                                      seed, conf, pay, regularizer)
                if alg == 'warm':
                    warm = model
                else:
                    aggregate[alg][name] += log['epochs'][log['best_epoch']-1]['dev']['reward_mills']
                state[alg] = model.numpy()
                report[alg] = log
            path = CHECKPOINTS/f'{name}_{seed}.npz'
            np.savez_compressed(path, **state)
            paths[path.name] = digest(path.read_bytes())
            save(REPORT/f'{name}_{seed}.json', dict(schedule_sha256=schedule, curves=report))
            print(name, seed, {a:round(r['epochs'][r['best_epoch']-1]['dev']['return_per_episode'],4)
                               for a,r in report.items()}, flush=True)
    selected = {alg:max(names,key=d.get) for alg,d in aggregate.items()}
    export = max(('fixed','replan'), key=lambda a:aggregate[a][selected[a]])
    save(LOCK, dict(plan_sha256=PROTOCOL_HASH, inputs=fingerprints('hybrid'), models=paths,
                    dev_reward_mills=aggregate, selected=selected, export=export))
    print('Selected', selected, export, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replace',action='store_true')
    train(parser.parse_args().replace)
