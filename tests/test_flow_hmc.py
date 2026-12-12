"""
Tests for joint NUTS on the flow toy model (flow_hmc.py): the numpyro model's log joint against
FlowPosterior.ln_post, the hyperprior distributions, the three initialization strategies, a short
reproducible NUTS run and HMCResult save/load. Uses the small posterior of tests/conftest.py.
"""
import os

os.environ.setdefault("PELARGIR_BACKEND", "numpy")

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

pytest.importorskip("flax")
pytest.importorskip("numpyro")

from pelargir import backend
jax = backend.import_jax()
import jax.numpy as jnp
from numpyro.infer.util import log_density, potential_energy, constrain_fn

from pelargir.flows import data as fd
from pelargir.inference import flow_inference as fi
from pelargir.inference import flow_hmc as fh

from conftest import near_truth_points


## the test's NUTS run twice in a fresh process, as conftest's post; argv: output .npz, tests directory
REPRO_SCRIPT = r'''
import sys, numpy as np
sys.path.insert(0, sys.argv[2])
import conftest
from pelargir.flows import data as fd
from pelargir.inference import flow_inference as fi, flow_hmc as fh
toy = fi.simulate_toy_data(fi.FIDUCIAL, 7.0, conftest.LAMBDA, conftest.FBINS, seed=3)
post = conftest._small_post(toy, fd.NOISE_FLOOR)
kw = dict(num_warmup=15, num_samples=10, num_chains=2, init='truth', seed=3, progress=False)
runs = [fh.run_nuts(post, **kw) for _ in range(2)]
np.savez(sys.argv[1], theta=np.stack([r.theta for r in runs]), y=np.stack([r.y for r in runs]))
'''


def test_prior_distributions_match_log_hyperprior():
    theta = fd.sample_context(np.random.default_rng(4), 50)
    priors = fh.prior_distributions()
    lp = sum(np.asarray(priors[name].log_prob(jnp.asarray(theta[:, j]))) for j, name in enumerate(fd.CONTEXT_NAMES))
    assert_allclose(lp, np.asarray(fi.log_hyperprior(jnp.asarray(theta))), rtol=1e-12)


def test_model_log_joint_is_ln_post(post):
    model = fh.make_model(post)
    th, y = near_truth_points(post, 3)
    for i in range(3):
        lj, _ = log_density(model, (fh.model_args(post),), {}, fh._as_sites(th[i], y[i]))
        assert_allclose(float(lj), float(post.ln_post(th[i:i+1], y[i:i+1])[0]), rtol=1e-12)


@pytest.mark.parametrize("strategy", fh.INIT_STRATEGIES)
def test_initial_values(post, strategy):
    model = fh.make_model(post)
    init, info = fh.initial_values(post, model, strategy, num_chains=3, seed=2, map_steps=100)
    assert set(init) == set(fd.CONTEXT_NAMES) | {'y'}
    assert all(v.shape[0] == 3 for v in init.values()) and init['y'].shape == (3, post.data.fs.size)
    ## the jitter makes the chains distinct
    assert np.unique(np.asarray(init['m_mu'])).size == 3
    for c in range(3):
        u = {k: v[c] for k, v in init.items()}
        assert np.isfinite(float(potential_energy(model, (fh.model_args(post),), {}, u)))
        theta, _ = fh._from_sites(constrain_fn(model, (fh.model_args(post),), {}, u))
        assert np.isfinite(float(fi.log_hyperprior(jnp.asarray(theta[None]))[0]))
    if strategy == 'map':
        start = float(post.ln_post(np.asarray(info['start_theta'])[None], np.asarray(info['start_y'])[None])[0])
        found = float(post.ln_post(np.asarray(info['theta'][0])[None], np.asarray(info['y'][0])[None])[0])
        assert found > start


def test_single_chain_nuts(post):
    '''One chain runs (numpyro wants its init without the chain axis) and keeps the chain axis in the result.'''
    res = fh.run_nuts(post, num_warmup=8, num_samples=5, num_chains=1, init='truth', seed=2, progress=False)
    assert res.theta.shape == (1, 5, 8) and res.y.shape == (1, 5, post.data.fs.size) and res.S.shape == res.y.shape
    assert all(v.shape == (1, 5) for v in res.extra.values())
    assert np.all(np.isfinite(np.asarray(fi.log_hyperprior(jnp.asarray(res.theta.reshape(-1, 8))))))
    assert {'n_eff', 'r_hat', 'mean'} <= set(res.meta['summary']['m_mu'])
    seconds, steps = fh.time_warmup(post, 5, num_chains=1)
    assert seconds > 0 and steps.shape == (1, 5) and np.all(steps >= 1)


def test_short_nuts_run_is_reproducible_and_round_trips(post, tmp_path):
    '''
    A short run's shapes, support, diagnostics and save/load; and that a seed gives bit-identical chains. The repeat
    runs in a subprocess with deterministic GPU ops: without them the scatter-add in the resolved-GB term's gradient
    varies in the last bits, which NUTS turns into a different chain (about 1 run in 5); the flag cannot be set for
    the whole suite, since it raises the forward simulator's compiled memory above test_flows' bound.
    '''
    import subprocess
    import sys
    kw = dict(num_warmup=15, num_samples=10, num_chains=2, init='truth', seed=3, progress=False)
    res = fh.run_nuts(post, **kw)
    assert res.theta.shape == (2, 10, 8) and res.y.shape == (2, 10, post.data.fs.size)
    assert np.all(np.isfinite(res.theta)) and np.all(np.isfinite(res.y))
    assert set(res.extra) == set(fh.EXTRA_FIELDS) and res.extra['num_steps'].shape == (2, 10)
    assert {'n_eff', 'r_hat', 'mean'} <= set(res.meta['summary']['m_mu'])
    ## every draw is inside the prior's support
    assert np.all(np.isfinite(np.asarray(fi.log_hyperprior(jnp.asarray(res.theta.reshape(-1, 8))))))
    tests = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, XLA_FLAGS=(os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true").strip(),
               PYTHONPATH=os.pathsep.join(filter(None, [os.path.join(tests, os.pardir), os.environ.get("PYTHONPATH")])))
    out = subprocess.run([sys.executable, "-c", REPRO_SCRIPT, str(tmp_path/"repro.npz"), tests], env=env,
                         capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-3000:]
    runs = np.load(tmp_path/"repro.npz")
    assert runs['theta'].shape == (2,) + res.theta.shape and np.all(np.isfinite(runs['theta']))
    assert_array_equal(runs['theta'][1], runs['theta'][0])
    assert_array_equal(runs['y'][1], runs['y'][0])
    res.save(tmp_path/"hmc.npz")
    loaded = fh.HMCResult.load(tmp_path/"hmc.npz")
    assert_array_equal(loaded.theta, res.theta)
    assert_array_equal(loaded.y, res.y)
    assert all(np.array_equal(loaded.extra[k], res.extra[k]) for k in res.extra)
    assert loaded.meta == res.meta
    ## S_gw is the model's deterministic site, max(10**y - C, 0) of each draw
    assert_allclose(res.S, fd.unshift(res.y, post.floor), rtol=1e-12)
    assert_array_equal(loaded.S, res.S)
    assert res.meta['settings']['floor'] == post.floor and res.meta['settings']['cutoff_frac'] == 0.0


def test_offset_cutoff_s_site_is_zero_up_to_the_slab_top(post_cut):
    '''
    For an 'offset-cutoff' posterior the deterministic 'S' is unshift with the cutoff: 0 up to x_top = log10(C + S_cut)
    (also between log10 C and x_top), above S_cut beyond it; and a short NUTS run records exactly that.
    '''
    model = fh.make_model(post_cut)
    th, y = near_truth_points(post_cut, 1)
    lc, top = np.log10(post_cut.floor), fd.slab_top(post_cut.floor, post_cut.cutoff_frac)
    y = y[0].copy()
    y[-3:] = [lc - 0.2, 0.5*(lc + top), top + 1e-6]
    lj, tr = log_density(model, (fh.model_args(post_cut),), {}, fh._as_sites(th[0], y))
    S = np.asarray(tr['S']['value'])
    assert np.all(S[-3:-1] == 0) and S[-1] > post_cut.cutoff_frac*post_cut.floor
    assert_allclose(S, fd.unshift(y, post_cut.floor, cutoff_frac=post_cut.cutoff_frac), rtol=1e-14)
    assert_allclose(float(lj), float(post_cut.ln_post(th[:1], y[None])[0]), rtol=1e-12)
    res = fh.run_nuts(post_cut, num_warmup=8, num_samples=5, num_chains=2, init="truth", seed=1, progress=False)
    assert np.all(np.isfinite(res.theta)) and res.meta['settings']['cutoff_frac'] == fd.CUTOFF_FRAC
    assert_allclose(res.S, fd.unshift(res.y, post_cut.floor, cutoff_frac=post_cut.cutoff_frac), rtol=1e-12)

