"""Export fixed-suffix policies with the same per-query schema as the replan policies."""
from .catalog import ROOT, RESULTS, load
from .dataset import compressed, read, records
from .reference import trajectory


def fixed_rows():
    seeds = load(ROOT/'config.json')['seeds']
    source = iter(records(RESULTS/'reads.jsonl.gz'))
    for ep, words in zip(read('test'), records(RESULTS/'decisions.jsonl.gz'), strict=True):
        assert ep['id'] == words['episode']
        choices = {(v,s):list(trajectory(ep, words[f'{v}_fixed_{s}'])) for v in ('lex','hybrid') for s in seeds}
        for t, _, _, y, _, target in trajectory(ep, words['expert']):
            if y == 4:
                rec = next(source)
                assert (rec['episode'],rec['turn'],rec['expected']) == (ep['id'],t,sorted(target))
                for (v,s), trace in choices.items():
                    _, _, _, a, _, live = trace[t-1]
                    rec[v][str(s)] = sorted(live) if a == 4 else []
                    rec[v+'_action'][str(s)] = a
                yield rec
    assert next(source, None) is None


if __name__ == '__main__':
    compressed(RESULTS/'reads_fixed.jsonl.gz', fixed_rows())
