"""CPU training for one or both feature sets. No test episodes are read here."""
import argparse
import time
import numpy as np
import torch
from .catalog import ROOT, RESULTS, load, save, digest, encoded
from .dataset import DATA, read
from .engine import LEGAL, advantages, combined, counts, coupled_draws, group, payoff_matrix, rollout
from .features import features

HEADS = ROOT / 'models'
ALGS = ('warm', 'sft', 'rtg', 'fixed', 'replan')


def log_policy(x, weight):
    raw = x @ weight[:-1] + weight[-1]
    permitted = torch.from_numpy(LEGAL)
    return raw.unsqueeze(-2).masked_fill(~permitted, -1.e8).log_softmax(-1)


def selected(logp, before, action):
    offset = torch.from_numpy((before != 0).astype(np.int64) * 6 + action)
    return logp.flatten(-2).gather(-1, offset.unsqueeze(-1)).squeeze(-1)


def evaluate(groups, model, weight, pay):
    with torch.no_grad():
        table = log_policy(model, weight).argmax(-1).numpy()
    stats = []
    for batch in groups.values():
        stats.append(counts(batch, rollout(batch, table[batch.ids], pay)))
    return combined(stats)


def make_schedule(groups, seed, conf, warm):
    rng = np.random.default_rng(seed + 127)
    prefix = conf['warm_per_bucket']
    items = {}
    for key, batch in groups.items():
        order = rng.permutation(len(batch.ids))
        items[key] = order[:prefix] if warm else order[prefix:]
    n_epochs = conf['warm_epochs'] if warm else conf['epochs']
    size = prefix if warm else conf['batch_size']
    schedule = []
    for _ in range(n_epochs):
        shuffled = []
        for key, pool in items.items():
            assert not len(pool) % size
            for indices in np.split(rng.permutation(pool), len(pool)//size):
                shuffled.append((key, indices))
        rng.shuffle(shuffled)
        schedule.append(shuffled)
    return schedule


def optimize(alg, initial, train, dev, x, order, seed, conf, pay, regularizer=None):
    start = time.perf_counter()
    param = initial.detach().clone().requires_grad_()
    opt = torch.optim.AdamW([param], lr=conf['warm_lr' if alg == 'warm' else 'rl_lr'], weight_decay=.001)
    rng = np.random.default_rng(seed + 1771)
    best_score = -float('inf')
    history = []
    copies = conf['rollouts']
    for epoch, plan in enumerate(order, 1):
        losses, gradients = [], []
        changed = invalid = decisions = 0
        for key, indices in plan:
            section = train[key]
            sample = section.subset(indices)
            logp = log_policy(x[torch.from_numpy(sample.ids)], param)
            if alg in ('warm', 'sft'):
                loss = -selected(logp, sample.before, sample.labels).mean()
            else:
                sample = section.subset(indices.repeat(copies))
                probs = logp.detach().exp().numpy().repeat(copies, axis=0)
                table = coupled_draws(probs, rng.random(sample.ids.shape))
                trace = rollout(sample, table, pay, alg)
                adv = advantages(trace, alg, copies)
                changed += trace['changed']
                invalid += trace['invalid']
                decisions += sample.ids.size
                chosen = selected(logp.repeat_interleave(copies, dim=0), trace['pre'], trace['actions'])
                loss = -(chosen * torch.from_numpy(adv.astype('float32'))).mean()
            if regularizer is not None:
                active = sample.before if alg in ('warm', 'sft') else trace['pre']
                ids = x[torch.from_numpy(section.ids[indices])]
                loss = loss + regularizer(param, ids, logp, active)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_([param], 1., error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
            gradients.append(float(grad))
        metrics = evaluate(dev, x, param, pay)
        history.append(dict(epoch=epoch, dev=metrics, loss=float(np.mean(losses)),
                            grad_norm=float(np.mean(gradients)), interventions=decisions,
                            replanned_changes=changed, fixed_invalid=invalid))
        if metrics['reward_mills'] > best_score:
            best_score = metrics['reward_mills']
            best = param.detach().clone()
            best_epoch = epoch
    return best, dict(best_epoch=best_epoch, epochs=history, seconds=round(time.perf_counter()-start, 3))


def fingerprints(feature):
    paths = [ROOT/'config.json', DATA/'messages.jsonl.gz', DATA/'train.jsonl.gz', DATA/'dev.jsonl.gz']
    if feature == 'hybrid':
        paths.append(DATA/'qwen'/'logits.npy')
    return {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in paths}


def run(views, seeds=None, replace=False):
    torch.set_num_threads(2)
    conf = load(ROOT / 'config.json')
    pay = payoff_matrix(conf)
    rows = read('messages')
    groups = {name: group(rows, read(name), conf) for name in ('train','dev')}
    matrices = features(rows, conf, 'hybrid' in views)
    HEADS.mkdir(exist_ok=True)
    for seed in seeds or conf['seeds']:
        orders = [make_schedule(groups['train'], seed, conf, warm) for warm in (True, False)]
        signature = digest(encoded([[[(key, idx.tolist()) for key, idx in batch] for batch in seq] for seq in orders]))
        for view in views:
            path = HEADS / f'{view}_{seed}.npz'
            report = RESULTS / 'training' / f'{view}_{seed}.json'
            if path.exists() and report.exists() and not replace:
                meta = load(report)
                assert meta['inputs'] == fingerprints(view) and meta['model_sha256'] == digest(path.read_bytes())
                continue
            x = torch.from_numpy(matrices[view])
            checkpoints = {}
            results = {}
            warm = torch.zeros((x.shape[1] + 1, 6))
            for alg in ALGS:
                w, info = optimize(alg, warm, groups['train'], groups['dev'], x,
                                   orders[int(alg != 'warm')], seed, conf, pay)
                if alg == 'warm':
                    warm = w
                checkpoints[alg] = w.numpy()
                results[alg] = info
                v = info['epochs'][info['best_epoch']-1]['dev']
                print(view, seed, alg, 'best', info['best_epoch'], 'dev', round(v['read'], 4),
                      'return', round(v['return_per_episode'], 3), 'seconds', info['seconds'], flush=True)
            np.savez_compressed(path, **checkpoints)
            save(report, dict(seed=seed, view=view, inputs=fingerprints(view), model_sha256=digest(path.read_bytes()),
                              schedule_sha256=signature, torch=str(torch.__version__), numpy=np.__version__, curves=results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--view', choices=['lex', 'hybrid', 'both'], default='both')
    parser.add_argument('--seed', type=int, action='append')
    parser.add_argument('--replace', action='store_true')
    args = parser.parse_args()
    run(['lex','hybrid'] if args.view == 'both' else [args.view], args.seed, args.replace)
