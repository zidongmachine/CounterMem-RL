import unittest
from countermem.catalog import ROOT, RESULTS, catalog, digest, load, prompts
from countermem.dataset import read
from countermem.reference import apply, check, payment
from countermem.storage import Vault

try:
    import numpy as np
except ImportError:
    np = None


class PublicData(unittest.TestCase):
    def test_catalog(self):
        rows = catalog()
        self.assertEqual(len(rows), 12960)
        self.assertEqual(len({r['text'] for r in rows}), len(rows))
        # An accidental label, split or family field in the prompt changes this digest.
        only_text = [dict(text=r['text']) for r in rows]
        self.assertEqual(prompts(only_text), prompts(rows))
        meta = load(ROOT/'data'/'qwen'/'cache.json')
        self.assertEqual(digest(prompts(rows)), meta['prompt_sha256'])

    def test_set_semantics(self):
        s = apply(frozenset(), 0, 1)
        self.assertEqual(apply(s, 0, 2), {1})
        self.assertEqual(apply(s, 5, 32), {1,32})
        self.assertEqual(apply(s, 1, 2), {2})
        self.assertEqual(apply(s, 2, 2), set())
        self.assertEqual(apply(frozenset(), 1, 1), set())
        self.assertEqual(apply(frozenset(), 5, 1), set())

    def test_revocation(self):
        keys = [('A','P','x'), ('B','P','x'), ('A','P','y'), ('A','Q','x')]
        vault = Vault()
        for key in keys:
            vault.operate(key, 0, 1)
        vault.revoke_key(keys[0])
        vault.operate(keys[0], 0, 2)
        self.assertEqual(set(vault.values), set(keys[1:]))
        vault.revoke_user('A')
        vault.operate(('A','Z','new'), 0, 3)
        self.assertEqual(set(vault.values), {keys[1]})

    def test_published_decisions(self):
        check()

    def test_calibration_and_exports(self):
        from countermem.check_extras import check_extras
        check_extras()


@unittest.skipUnless(np is not None, 'NumPy required for vector tests')
class Counterfactuals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from countermem.engine import group, payoff_matrix
        cls.config = load(ROOT/'config.json')
        cls.pay = payoff_matrix(cls.config)
        cls.grouped = group(read('messages'), read('test'), cls.config)

    def test_coupling(self):
        from countermem.engine import LEGAL, coupled_draws
        prob = LEGAL / LEGAL.sum(1, keepdims=True)
        uniform = np.array([[0., .24, .7, .999]])
        table = coupled_draws(np.broadcast_to(prob, (1,4,2,6)), uniform)
        self.assertEqual(table.tolist(), [[[0,1],[0,2],[3,4],[4,5]]])

    def test_vector_replay_matches_reference(self):
        from countermem.engine import LEGAL, rollout
        rng = np.random.default_rng(311)
        for batch in self.grouped.values():
            sample = batch.subset([0,1,2])
            n,h = sample.ids.shape
            draws = np.stack([rng.choice(np.flatnonzero(mask), size=(n,h)) for mask in LEGAL], -1)
            for mode in ('fixed','replan'):
                trace = rollout(sample, draws, self.pay, mode)
                for r in range(n):
                    for omit in [None] + list(range(h)):
                        slots = [frozenset() for _ in range(batch.slots)]
                        total = 0
                        for t, key in enumerate(sample.keys[r]):
                            old = slots[key]
                            a = draws[r,t,int(bool(old))]
                            if t == omit:
                                a = 3
                            elif omit is not None and mode == 'fixed':
                                a = trace['actions'][r,t]
                            slots[key] = apply(old, a, t+1)
                            bits = sum(1 << (i-1) for i in slots[key])
                            total += payment(self.config, sample.labels[r,t], a, bits == sample.targets[r,t])
                            if omit is None:
                                self.assertEqual(bits, trace['post'][r,t])
                                self.assertEqual(a, trace['actions'][r,t])
                        if omit is None:
                            actual = total
                        else:
                            self.assertAlmostEqual((actual-total)/1000., trace['advantages'][r,omit])

    def test_replanning_repairs_empty_update(self):
        from countermem.engine import Batch, rollout
        b = Batch(np.array([[0,1,2]]), np.zeros((1,3), int), np.array([[0,1,4]]),
                  np.array([[0,1,2]]), np.array([[1,2,2]]), 1)
        table = np.array([[[0,1],[0,1],[4,4]]])
        fixed = rollout(b, table, self.pay, 'fixed')
        live = rollout(b, table, self.pay, 'replan')
        self.assertAlmostEqual(fixed['advantages'][0,0], .975)
        self.assertAlmostEqual(live['advantages'][0,0], -.025)
        self.assertEqual(fixed['invalid'], 1)
        self.assertEqual(live['changed'], 1)

    def test_bias_example(self):
        from countermem.gradient import LOGITS, exact
        value, grads, paths = exact(self.config, LOGITS)
        self.assertEqual(paths, 75)
        self.assertTrue(np.allclose(grads['rtg'], grads['replan'], atol=1.e-13))
        self.assertGreater(np.linalg.norm(grads['rtg']-grads['fixed']), .01)

    def test_dynamic_program_matches_path_enumeration(self):
        from countermem.gradient import exact
        from countermem.directions import dynamics, solve
        z = np.random.default_rng(99).normal(size=(1,3,6))
        dyn = dynamics(np.array([[0, 1, 4]]), self.config)
        value, grads = solve(z,dyn,1,gradients=True)
        ref, derivs, _ = exact(self.config, np.repeat(z[0,:,None,:], 2, axis=1))
        self.assertAlmostEqual(value,ref)
        for name in ('fixed','replan','reference'):
            target = derivs['rtg' if name=='reference' else name].sum(1)
            self.assertTrue(np.allclose(grads[name][0],target,atol=1.e-13))

    def test_current_action_does_not_enter_replan_baseline(self):
        from countermem.engine import rollout
        b = self.grouped[32,8].subset([0, 1])
        t = np.zeros((2,32,2), dtype=int)
        t[:,:,1] = 1
        t[:,8:] = 4
        def baseline():
            r = rollout(b,t,self.pay,'replan')
            return r['reward'].sum(1)/1000. - r['advantages'][:,0]
        expected = baseline()
        t[:,0] = 3
        self.assertTrue(np.allclose(expected, baseline(), atol=1.e-13))


if __name__ == '__main__':
    unittest.main()
