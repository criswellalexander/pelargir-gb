"""
Tests for the flow emulator (flows/zuko_base.py) and the per-galaxy rho_thresh of the JAX forward model:
per-galaxy thresholds against the thresholder on the materialized draws, hyperpriors, bands,
training sets, transforms, the Gauss-Legendre count marginalization, and save/load.

Runs under any backend (the forward-model reference is jax_thresholding, itself tested against
serial_array_sort); needs torch and zuko.
"""
import logging
import os

os.environ.setdefault("PELARGIR_BACKEND", "numpy")

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

pytest.importorskip("jax")
pytest.importorskip("zuko")
import torch
import jax
import jax.numpy as jnp

from pelargir import backend
from pelargir.flows import zuko_base as flows
from pelargir.sim import jax_population as jp
from pelargir.models import jax_thresholding as jt
from pelargir.inference.analytic_inference import GalacticBinaryPrior, PopulationHyperPrior
from pelargir.utils import get_amp_freq, lisa_noise_psd

xp = backend.xp
FIDUCIAL = np.array([0.6, 0.15, 3.31, 0.75, 0.33, 0.5])
FBINS = flows.model_fbins(1e-4, 6e-4, 2e-5)
DELF = FBINS[1] - FBINS[0]
BOUNDS = jp.prior_bounds(GalacticBinaryPrior(np.random.default_rng(0)))
## a small zuko architecture for tests that train whole emulators
SMALL_ZUKO = dict(transforms=3, hidden_size=None)


def forward_consts():
    import legwork as lw
    import astropy.units as u
    rx = lw.psd.approximate_response_function(FBINS*u.Hz, 19.09*u.mHz).value
    return FBINS + 0.5*DELF, lisa_noise_psd(FBINS, cpu=True), rx


# =============================================================================
# Per-galaxy rho_thresh in the forward model
# =============================================================================

@pytest.mark.parametrize("cut", [None, 1.0])
def test_per_galaxy_rho_matches_the_thresholder_on_the_same_draws(cut):
    edges, Sn, rx = forward_consts()
    thetas = np.stack([FIDUCIAL, [0.8, 0.1, 5.0, 0.5, 0.6, 1.0], [0.4, 0.2, 2.0, 1.0, 0.2, 0.0]])
    rhos = np.array([5.0, 7.0, 9.5])
    Ns = np.array([[30000, 20000, 25000], [22000, 31000, 18000]])
    key = jax.random.key(3)
    Nres, fg, mask, Nres_f = jp.jax_forward_model(key, thetas, Ns, BOUNDS, edges, Sn, rx, flows.DURATION, 1/DELF,
                                                  snr_thresh=rhos, batch_size=4, prefilter_snr=cut,
                                                  return_mask=True, return_nres_f=True)
    assert_array_equal(Nres_f[1:].sum(axis=0), Nres)
    Nr, Np = Ns.shape
    for r in range(Nr):
        for p in range(Np):
            g = r*Np + p
            draw = jp.sample_galaxy_draw(key, g, thetas[p], Ns[r, p], BOUNDS, out_module=xp)
            A, f = get_amp_freq(draw)
            r_N, r_fg, r_mask = jt.jax_threshold(xp.array([f, A]), edges, Sn, rx, flows.DURATION, 1/DELF,
                                                 snr_thresh=rhos[p], return_mask=True, prefilter_snr=None)
            assert int(Nres[r, p]) == int(jp._host(r_N))
            assert_allclose(fg[:, r, p], jp._host(r_fg), rtol=1e-12, atol=0)
            assert_array_equal(mask[:Ns[r, p], r, p], jp._host(r_mask))


def test_prefilter_above_the_smallest_rho_raises():
    edges, Sn, rx = forward_consts()
    with pytest.raises(ValueError, match="must not exceed"):
        jp.jax_forward_model(jax.random.key(0), np.stack([FIDUCIAL]*2), np.full((1, 2), 1000), BOUNDS, edges, Sn, rx,
                             flows.DURATION, 1/DELF, snr_thresh=np.array([7.0, 0.5]), prefilter_snr=1.0)


# =============================================================================
# Hyperpriors, bands
# =============================================================================

def test_hyperprior_matches_PopulationHyperPrior():
    ref = PopulationHyperPrior(xp.random.default_rng(0)).hyperprior_dict
    assert flows.CONTEXT_NAMES[:flows.N_POP] == GalacticBinaryPrior(None).pop_params == list(ref)
    for k, d in ref.items():
        mine = flows.HYPERPRIOR[k]
        if hasattr(d, 'loc'):
            assert (float(d.loc), float(d.scale)) == (mine.kwds['loc'], mine.kwds['scale'])
        else:
            assert float(d.a) == mine.args[0] and mine.kwds.get('scale', 1.0) == 1.0


def test_new_priors():
    c = flows.sample_context(np.random.default_rng(1), 20000)
    rho, loglam = c[:, 6], c[:, 7]
    assert rho.min() >= flows.RHO_MIN
    assert abs(np.median(rho) - 8) < 0.1
    assert np.log10(5e5) <= loglam.min() and loglam.max() <= np.log10(5e7)


def test_bands_partition_the_grid():
    fs = flows.model_fbins()[1:]
    bands = flows.make_bands(fs)
    assert [b.nf for b in bands] == [5]*9
    assert np.concatenate([np.arange(fs.size)[b.slice] for b in bands]).tolist() == list(range(fs.size))
    bands = flows.make_bands(fs, edges=[1e-4, 3e-4, 1e-3])
    assert [b.nf for b in bands] == [10, 35]
    assert_allclose(np.concatenate([b.fs for b in bands]), fs)
    with pytest.raises(ValueError, match="no bins"):
        flows.make_bands(fs, edges=[1e-4, 1.05e-4, 1e-3])


# =============================================================================
# Training sets
# =============================================================================

@pytest.fixture(scope="module")
def small_set(tmp_path_factory):
    ## lambda_tot ~ 1e5-2e5 keeps the set cheap while every bin still has unresolved binaries
    saved = flows.HYPERPRIOR['log10_lambda_tot']
    import scipy.stats as ss
    flows.HYPERPRIOR['log10_lambda_tot'] = ss.uniform(loc=5.0, scale=0.3)
    try:
        ts = flows.draw_training_set(24, 3, FBINS, seed=5, progress=False)
        ts2 = flows.draw_training_set(24, 3, FBINS, seed=5, max_binaries_per_batch=3e5, progress=False)
    finally:
        flows.HYPERPRIOR['log10_lambda_tot'] = saved
    path = tmp_path_factory.mktemp("ts")/"ts.npz"
    ts.save(path)
    return ts, ts2, flows.TrainingSet.load(path)


def test_training_set_shapes_reproducibility_and_bands(small_set):
    ts, ts2, loaded = small_set
    Nf = FBINS.size - 1
    assert ts.context.shape == (72, 8) and ts.nres_f.shape == (72, Nf) and ts.psd.shape == (72, Nf)
    assert_array_equal(ts.context[::3], ts.context[1::3])      ## realizations share their draw
    assert_array_equal(ts.nres_f, ts2.nres_f)
    ## foreground sums use an atomic segment_sum (~1e-16 run to run)
    assert_allclose(ts.psd, ts2.psd, rtol=1e-12, atol=0)
    assert np.all(ts.psd > 0)
    assert abs(ts.ntot.mean()/np.mean(10**ts.context[:, 7]) - 1) < 0.01
    for k in ('context', 'nres_f', 'psd', 'ntot', 'fbins'):
        assert_array_equal(getattr(loaded, k), getattr(ts, k))
    for b in flows.make_bands(ts.fs, bins_per_band=4):
        c, N, S = flows.band_view(ts, b)
        assert_array_equal(N, ts.nres_f[:, b.start:b.stop].sum(axis=1))
        assert S.shape == (72, b.nf)


class _Killed(Exception):
    pass


def kill_after(monkeypatch, n=None):
    '''
    Make jp._launch (each batch's kernel call) raise _Killed after n calls, as a job killed mid-run
    (n None: never). Returns the list of capacities it was called with.
    '''
    real = getattr(jp._launch, 'real', jp._launch)
    calls = []

    def wrapped(*args, **kwargs):
        if n is not None and len(calls) >= n:
            raise _Killed()
        calls.append(kwargs['capacity'])
        return real(*args, **kwargs)
    wrapped.real = real
    monkeypatch.setattr(jp, '_launch', wrapped)
    return calls


@pytest.fixture
def cheap_lambda(monkeypatch):
    import scipy.stats as ss
    monkeypatch.setitem(flows.HYPERPRIOR, 'log10_lambda_tot', ss.uniform(loc=5.0, scale=0.3))


def test_interrupted_runs_resume_to_the_same_set(tmp_path, monkeypatch, caplog, cheap_lambda):
    full = flows.draw_training_set(12, 2, FBINS, seed=7, progress=False)
    ## one galaxy per batch (each galaxy is one chunk of DRAW_CHUNK)
    kw = dict(progress=False, chunk_dir=tmp_path/"run", max_binaries_per_batch=4e5)
    caplog.set_level(logging.INFO, logger='pelargir')
    kill_after(monkeypatch, 5)
    with pytest.raises(_Killed):
        flows.draw_training_set(12, 2, FBINS, seed=7, **kw)
    assert "starting a new run: 24 galaxies" in caplog.text

    ## the resumed run batches differently and only runs what is left
    caplog.clear()
    calls = kill_after(monkeypatch)
    resumed = flows.draw_training_set(12, 2, FBINS, seed=7, **dict(kw, max_binaries_per_batch=1e9))
    k = resumed.meta['resumed_galaxies']
    assert "resuming from {}: {} of 24 galaxies done".format(tmp_path/"run", k) in caplog.text
    assert 0 < k < 24 and resumed.meta['simulated_galaxies'] == 24 - k
    assert len(calls) < 24
    assert_array_equal(resumed.nres_f, full.nres_f)
    assert_allclose(resumed.psd, full.psd, rtol=1e-12, atol=0)

    caplog.clear()
    again = flows.draw_training_set(12, 2, FBINS, seed=7, **kw)
    assert "is complete" in caplog.text and again.meta['simulated_galaxies'] == 0
    assert_array_equal(again.nres_f, full.nres_f)
    with pytest.raises(ValueError, match="different settings"):
        flows.draw_training_set(12, 2, FBINS, seed=8, **kw)


def test_resume_during_overflow_reruns(tmp_path, monkeypatch, cheap_lambda):
    ## tiny survivor buffers, so most galaxies overflow tier 0 and rerun at tier 1 (and some at tier 2)
    caps = (0.002, 0.01, None)
    full = flows.draw_training_set(12, 2, FBINS, seed=9, capacity_fracs=caps, progress=False)
    assert full.meta['overflow_reruns'] > 2
    kw = dict(progress=False, chunk_dir=tmp_path/"run", max_binaries_per_batch=4e5, capacity_fracs=caps)
    ## 24 tier-0 batches of one galaxy, then killed during tier 1
    kill_after(monkeypatch, 26)
    with pytest.raises(_Killed):
        flows.draw_training_set(12, 2, FBINS, seed=9, **kw)
    calls = kill_after(monkeypatch)
    resumed = flows.draw_training_set(12, 2, FBINS, seed=9, **kw)
    ## no galaxy goes through tier 0 again
    assert jp.tier_capacity(caps[0], jp.DRAW_CHUNK) not in calls
    assert resumed.meta['simulated_galaxies'] == 0
    assert_array_equal(resumed.nres_f, full.nres_f)
    assert_allclose(resumed.psd, full.psd, rtol=1e-12, atol=0)


def test_rows_without_their_flag_are_recomputed(tmp_path, cheap_lambda):
    kw = dict(progress=False, chunk_dir=tmp_path/"run")
    full = flows.draw_training_set(12, 2, FBINS, seed=7, **kw)
    ## a kill between writing a batch's results and its flags: results written, rows not marked done
    flags = np.lib.format.open_memmap(tmp_path/"run"/"next_tier.npy", mode='r+')
    nres = np.lib.format.open_memmap(tmp_path/"run"/"nres_f.npy", mode='r+')
    flags[[0, 5]] = 0
    nres[[0, 5]] = 12345
    flags.flush(); nres.flush()
    del flags, nres
    again = flows.draw_training_set(12, 2, FBINS, seed=7, **kw)
    assert again.meta['simulated_galaxies'] == 2
    assert_array_equal(again.nres_f, full.nres_f)


def test_training_set_does_not_depend_on_batching(small_set):
    ts, ts2, _ = small_set
    assert ts.meta['widths'] != ts2.meta['widths']
    assert_array_equal(ts.nres_f, ts2.nres_f)
    assert_allclose(ts.psd, ts2.psd, rtol=1e-12, atol=0)


# =============================================================================
# forward_galaxies: many galaxies at fixed shapes
# =============================================================================

def test_mask_free_batch_matches_the_masked_one():
    edges, Sn, rx = forward_consts()
    B, n_pad = 3, jp.pad_bucket(30000)
    args = (jp.galaxy_keys(jax.random.key(2), B), jnp.asarray(np.stack([FIDUCIAL]*B)), jnp.asarray([30000, 20000, 0]),
            *map(jnp.asarray, (edges, Sn, rx)), flows.DURATION, 1/DELF, jnp.asarray([5.0, 7.0, 9.0]),
            jnp.full(B, 1.0), BOUNDS, n_pad)
    for capacity in (None, 8192):
        a = jp._forward_batch(*args, capacity=capacity)
        b = jp._forward_batch(*args, capacity=capacity, with_mask=False)
        assert len(b) == 3
        assert_array_equal(np.asarray(a[0]), np.asarray(b[0]))
        assert_array_equal(np.asarray(a[3]), np.asarray(b[2]))
        ## the foreground sums use an atomic segment_sum (~1e-16 run to run)
        assert_allclose(np.asarray(a[1]), np.asarray(b[1]), rtol=1e-12, atol=0)


## chunk-boundary cases (N < K, N = K, N = 2K + 1, N = 0), a galaxy large enough to overflow small
## survivor buffers (fiducial, N = 1e5, ~2000 survivors), and mixed sizes
CHUNK_K = 4096
CHUNK_NS = np.array([3000, CHUNK_K, 2*CHUNK_K + 1, 0, 100000, 61000, 5*CHUNK_K, 17, 45000])


@pytest.mark.parametrize("variant", ["default", "width 1", "overflow", "unfiltered"])
def test_forward_galaxies_matches_the_thresholder(variant):
    edges, Sn, rx = forward_consts()
    consts = (edges, Sn, rx, flows.DURATION, 1/DELF)
    thetas = np.stack([FIDUCIAL, [0.8, 0.1, 5.0, 0.5, 0.6, 1.0], [0.4, 0.2, 2.0, 1.0, 0.2, 0.0]]*3)
    thetas[4] = FIDUCIAL
    Ns, K = CHUNK_NS, CHUNK_K
    rhos = np.array([5.0, 7.0, 9.5]*3)
    rhos[4] = 7.0
    idx = np.arange(100, 109)
    key = jax.random.key(4)
    kw = {"default": {}, "width 1": dict(widths={int(b): 1 for b in jp.chunk_buckets(Ns, K)}),
          "overflow": dict(capacity_fracs=(0.002, 0.01, None)), "unfiltered": dict(prefilter_snr=None)}[variant]
    nres_f, fg, info = jp.forward_galaxies(key, idx, thetas, Ns, rhos, consts, BOUNDS, K=K, **kw)
    n_buckets = len(np.unique(jp.chunk_buckets(Ns, K)))
    if variant == "overflow":
        assert info['overflow'] > 0
    else:
        assert info['overflow'] == 0
    ## a bucket's short last batch may add one more width
    assert info['compiles'] <= 2*n_buckets*len(kw.get('capacity_fracs', jp.CAPACITY_FRACS))
    ## every galaxy runs once in the first pass (a batch must not spill into the next bucket)
    assert info['simulated'] == Ns.size
    assert sum(b['binaries'] for b in info['buckets'] if b['tier'] == 0) == Ns.sum()
    for i in range(Ns.size):
        if Ns[i] == 0:
            assert not nres_f[i].any() and not fg[i].any()
            continue
        draw = jp.sample_galaxy_draw_chunked(key, int(idx[i]), thetas[i], Ns[i], K, BOUNDS, out_module=xp)
        assert draw.shape == (4, Ns[i])
        A, f = get_amp_freq(draw)
        r_N, r_fg, r_mask = jt.jax_threshold(xp.array([f, A]), edges, Sn, rx, flows.DURATION, 1/DELF,
                                             snr_thresh=rhos[i], prefilter_snr=None, return_mask=True)
        assert nres_f[i, 1:].sum() == int(jp._host(r_N))
        assert nres_f[i].sum() == int(jp._host(r_mask).sum())
        assert_allclose(fg[i], jp._host(r_fg), rtol=1e-12, atol=0)


def fit_inputs():
    '''forward_galaxies inputs on CHUNK_NS, and fit_widths' device constants on JAX's default device.'''
    edges, Sn, rx = forward_consts()
    consts = (edges, Sn, rx, flows.DURATION, 1/DELF)
    dev = jax.devices()[0]
    dev_consts = [jax.device_put(np.asarray(c, dtype=np.float64), dev) for c in (edges, Sn, rx)] + list(consts[3:])
    thetas = np.stack([FIDUCIAL]*CHUNK_NS.size)
    return consts, dev_consts, dev, thetas


def test_fit_widths_narrows_wide_buckets_to_the_budget(monkeypatch):
    consts, dev_consts, dev, thetas = fit_inputs()
    key, K, cap = jax.random.key(6), CHUNK_K, jp.CAPACITY_FRACS[0]
    wide = {int(b): 8 for b in jp.chunk_buckets(CHUNK_NS, K)}
    _, at8 = jp.fit_widths(wide, cap, key, dev_consts, BOUNDS, 10**15, dev, K)
    assert all(r['width'] == 8 for r in at8)
    need8 = {r['n_chunks']: r['compiled_bytes'] for r in at8}
    big = max(need8)
    budget = need8[big]//2
    fitted, checks = jp.fit_widths(wide, cap, key, dev_consts, BOUNDS, budget, dev, K)
    assert all(r['compiled_bytes'] <= budget for r in checks)
    ## memory is linear in the width, so halving the budget about halves the widest bucket
    assert 3 <= fitted[big] <= 4
    assert all(fitted[nc] == 8 for nc in need8 if need8[nc] <= budget)

    ## forward_galaxies narrows caller-given widths too, without changing its results
    ref = jp.forward_galaxies(key, np.arange(CHUNK_NS.size), thetas, CHUNK_NS, 7.0, consts, BOUNDS, K=K)
    monkeypatch.setattr(jp, 'device_budget', lambda devices=None: budget)
    nres_f, fg, info = jp.forward_galaxies(key, np.arange(CHUNK_NS.size), thetas, CHUNK_NS, 7.0, consts, BOUNDS,
                                           widths=wide, K=K, devices=[dev])
    assert info['widths'] == fitted
    assert any(c['width'] < c['width_guess'] for c in info['width_checks'])
    assert_array_equal(nres_f, ref[0])
    assert_allclose(fg, ref[1], rtol=1e-12, atol=0)


@pytest.mark.parametrize("n_chunks,frac", [(1, 0.16), (2, None), (50, 0.5)])
def test_galaxy_bytes_bounds_the_compiled_memory(n_chunks, frac):
    '''The width model's first guess is not above XLA's compiled memory on this device (production K).'''
    _, dev_consts, dev, _ = fit_inputs()
    K, W = jp.DRAW_CHUNK, 2
    _, (rec,) = jp.fit_widths({n_chunks: W}, frac, jax.random.key(0), dev_consts, BOUNDS, 10**15, dev, K)
    assert rec['compiled_bytes'] <= W*jp.galaxy_bytes(n_chunks, K, jp.tier_capacity(frac, n_chunks*K))


MULTI_DEVICE_SCRIPT = r'''
import sys, numpy as np, scipy.stats as ss
from pelargir import backend; backend.set_backend("jax"); jax = backend.import_jax()
from pelargir.flows import data as fd
from pelargir.sim import jax_population as jp
assert len(jax.local_devices()) == 2, jax.local_devices()
fd.HYPERPRIOR["log10_lambda_tot"] = ss.uniform(loc=4.0, scale=0.3)
fbins = fd.model_fbins(1e-4, 3e-4, 2e-5)
consts, bounds = fd._forward_consts(fbins)
## forward_galaxies on 1 and 2 devices, one galaxy per batch so both devices get work
ctx = fd.sample_context(np.random.default_rng(2), 12)
Ns = np.random.default_rng(3).integers(0, 30000, 12)
K = 4096
widths = {int(b): 1 for b in jp.chunk_buckets(Ns, K)}
one = jp.forward_galaxies(jax.random.key(1), np.arange(12), ctx[:, :6], Ns, ctx[:, 6], consts, bounds, widths=widths, K=K, devices=1)
two = jp.forward_galaxies(jax.random.key(1), np.arange(12), ctx[:, :6], Ns, ctx[:, 6], consts, bounds, widths=widths, K=K, devices=2)
assert (one[0] == two[0]).all()
assert np.allclose(one[1], two[1], rtol=1e-12, atol=0)
assert min(two[2]["device_batches"].values()) > 0, two[2]["device_batches"]
## the progress bar, updated from both device threads, changes nothing
from pelargir.log_utils import setup_logging
setup_logging()
shown = jp.forward_galaxies(jax.random.key(1), np.arange(12), ctx[:, :6], Ns, ctx[:, 6], consts, bounds, widths=widths, K=K, devices=2, progress=True)
assert (shown[0] == two[0]).all() and np.allclose(shown[1], two[1], rtol=1e-12, atol=0)
## a run killed on 2 devices resumes on 1 to the same set
full = fd.draw_training_set(8, 2, fbins, seed=4, progress=False, devices=1)
class Killed(Exception):
    pass
real, calls = jp._launch, []
def killing(*a, **k):
    if len(calls) >= 5:
        raise Killed()
    calls.append(1)
    return real(*a, **k)
jp._launch = killing
try:
    fd.draw_training_set(8, 2, fbins, seed=4, progress=False, devices=2, chunk_dir=sys.argv[1], max_binaries_per_batch=1)
    raise SystemExit("not killed")
except Killed:
    pass
jp._launch = real
res = fd.draw_training_set(8, 2, fbins, seed=4, progress=False, devices=1, chunk_dir=sys.argv[1])
assert 0 < res.meta["resumed_galaxies"] < 16, res.meta["resumed_galaxies"]
assert (res.nres_f == full.nres_f).all() and np.allclose(res.psd, full.psd, rtol=1e-12, atol=0)
print("MULTI-DEVICE OK", two[2]["device_batches"], res.meta["resumed_galaxies"])
'''


def test_multiple_devices_give_the_same_results(tmp_path):
    '''Two (CPU) devices: same results as one, both used, with or without the progress bar, and a run killed on two
    resumes on one.'''
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if not k.startswith("PELARGIR_")}
    env.update(JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=2",
               PYTHONPATH=os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
    res = subprocess.run([sys.executable, "-c", MULTI_DEVICE_SCRIPT, str(tmp_path/"run")], env=env,
                         capture_output=True, text=True, timeout=900)
    assert res.returncode == 0 and "MULTI-DEVICE OK" in res.stdout, res.stderr[-3000:]
    ## the bar ran (tqdm writes to stderr)
    assert "tier 0" in res.stderr


def test_forward_galaxies_checks_the_prefilter():
    edges, Sn, rx = forward_consts()
    with pytest.raises(ValueError, match="must not exceed"):
        jp.forward_galaxies(jax.random.key(0), [0], [FIDUCIAL], [1000], [0.5], (edges, Sn, rx, flows.DURATION, 1/DELF),
                            BOUNDS)
    with pytest.raises(ValueError, match="RHO_MIN"):
        flows.draw_training_set(2, 1, FBINS, seed=0, prefilter_snr=1.5, progress=False)


# =============================================================================
# Transforms
# =============================================================================

@pytest.mark.parametrize("cutoff_frac,slab_shape", [(0.0, 'uniform'), (flows.CUTOFF_FRAC, 'uniform'),
                                                     (flows.CUTOFF_FRAC, 'truncnorm')])
def test_band_transform_round_trip_and_jacobian(cutoff_frac, slab_shape):
    rng = np.random.default_rng(2)
    N = rng.integers(0, 500, 200)
    S = 10**rng.uniform(-41, -37, (200, 3))
    S[rng.uniform(size=S.shape) < 0.3] = 0.0
    ## 'offset-cutoff': some values in (0, S_cut], which go to the slab
    if cutoff_frac > 0:
        S[rng.uniform(size=S.shape) < 0.1] = 0.5*cutoff_frac*flows.NOISE_FLOOR
    sl = flows.in_slab(S, flows.NOISE_FLOOR, cutoff_frac)
    t = flows.BandTransform(3).fit(N, S, rng, cutoff_frac=cutoff_frac, slab_shape=slab_shape)
    assert float(t.floor) == flows.NOISE_FLOOR and float(t.slab) == flows.SLAB_DEX
    assert float(t.cutoff_frac) == cutoff_frac and float(t.truncnorm) == float(slab_shape == 'truncnorm')
    u, v = rng.uniform(size=200), rng.uniform(size=(200, 3))
    z, logdet = t(torch.as_tensor(N + u), torch.as_tensor(S), torch.as_tensor(v))
    N_back, S_back = t.inverse(z)
    assert_array_equal(N_back.numpy(), N)
    ## slab bins come back as exact zeros, within [x_top - slab, x_top]; S far below C loses relative precision to
    ## the shift
    x = z.numpy()[:, 1:]*t.scale.numpy()[1:] + t.loc.numpy()[1:]
    top = flows.slab_top(flows.NOISE_FLOOR, cutoff_frac)
    assert np.all((x[sl] <= top + 1e-12) & (x[sl] >= top - flows.SLAB_DEX - 1e-12)) and np.all(x[~sl] > top)
    assert np.all(S_back.numpy()[sl] == 0)
    assert_allclose(S_back.numpy()[~sl], S[~sl], rtol=1e-9)
    ## log|det| against the Jacobian of (N_deq, S of bins above the slab, v of slab bins) -> z
    for i in np.flatnonzero(sl.any(axis=1) & (~sl).any(axis=1))[:4]:
        zero = torch.as_tensor(sl[i])

        def g(p):
            Si = torch.where(zero, torch.zeros_like(p[1:]), p[1:])
            vi = torch.where(zero, p[1:], torch.full_like(p[1:], 0.5))
            return t(p[:1], Si[None], vi[None])[0][0]

        p0 = torch.cat([torch.as_tensor([N[i] + u[i]]), torch.as_tensor(np.where(sl[i], v[i], S[i]))]).to(torch.float64)
        J = torch.autograd.functional.jacobian(g, p0)
        ## (the slab map runs downward in v, so the determinant can be negative: compare log|det|)
        assert_allclose(logdet[i].item(), torch.slogdet(J)[1].item(), rtol=1e-11)
    ## the flax base fits the same transform from the same draws (where flax is installed)
    import importlib.util
    if importlib.util.find_spec("flax") is not None and importlib.util.find_spec("distrax") is not None:
        from pelargir.flows import flax_base as ff
        tf = ff.fit_band_transform(N, S, np.random.default_rng(7), 4.0, cutoff_frac=cutoff_frac, slab_shape=slab_shape)
        tz = flows.BandTransform(3).fit(N, S, np.random.default_rng(7), cutoff_frac=cutoff_frac, slab_shape=slab_shape)
        assert_allclose(tz.loc.numpy(), np.asarray(tf.loc), rtol=1e-14)
        ## and the same slab map and Jacobian
        vt = torch.as_tensor(v[:5])
        for a, b in zip(tz.slab_x(vt), ff._slab_x(tf, jnp.asarray(v[:5]))):
            assert_allclose(a.numpy(), np.asarray(b), rtol=1e-13)
    ## the v2 transform (C = 0) has no slab: zeros are refused
    with pytest.raises(ValueError, match="positive"):
        flows.BandTransform(3).fit(N, S, rng, floor=0.0)


def test_v3_saves_load_as_the_offset_mode(tmp_path, small_set):
    '''A v3 save (no cutoff or slab-shape buffers) loads as 'offset' with a uniform slab.'''
    import json
    ts = small_set[0]
    em, _ = flows.train_emulator(ts, bands=flows.make_bands(ts.fs, bins_per_band=10), n_epochs=1, progress=False,
                                 flow_kwargs=SMALL_ZUKO, cutoff_frac=0.0)
    em.save(tmp_path)
    with open(tmp_path/'emulator.json') as fh:
        meta = json.load(fh)
    assert meta['format'] == 'pelargir-zuko-v4'
    meta['format'] = 'pelargir-zuko-v3'
    with open(tmp_path/'emulator.json', 'w') as fh:
        json.dump(meta, fh)
    state = torch.load(tmp_path/'emulator.pt')
    for k in [k for k in state if k.endswith(('transform.cutoff_frac', 'transform.truncnorm'))]:
        del state[k]
    torch.save(state, tmp_path/'emulator.pt')
    old = flows.BandedFlowEmulator.load(tmp_path)
    assert old.cutoff_frac == 0.0 and old.zero_handling == 'offset'
    N = np.stack([flows.band_view(ts, b)[1] for b in em.bands], axis=1)
    S = ts.psd[:5].copy()
    S[:, 3] = 0.0
    assert_array_equal(old.log_prob(ts.context[:5], N[:5], S), em.log_prob(ts.context[:5], N[:5], S))


# =============================================================================
# Count marginalization and save/load
# =============================================================================

@pytest.fixture(scope="module")
def toy_flow():
    '''A flow fitted to N ~ Poisson(lam(c)), log10 S ~ N(-38 + 0.3 c, 0.05), c ~ U(0,1).'''
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n = 20000
    c = rng.uniform(size=(n, 1))
    lam = 20 + 30*c[:, 0]
    N = rng.poisson(lam)
    S = 10**(-38 + 0.3*c + 0.05*rng.standard_normal((n, 1)))
    band = flows.FrequencyBand(0, 0, 1, np.array([1e-4]))
    ## the architecture these tolerances were set for (3 transforms, conditioners of 2 x 10*features)
    flow = flows.BandFlow(band, n_context=1, transforms=3, hidden_size=20)
    flows.train_band_flow(flow, c, N, S, n_epochs=6, batch_size=256, lr=3e-3, seed=0, progress=False)
    return flow.eval()


def test_count_quadrature_converges_and_recovers_the_joint_density(toy_flow):
    import scipy.stats as ss
    rng = np.random.default_rng(9)
    c = rng.uniform(size=(300, 1))
    lam = 20 + 30*c[:, 0]
    N = rng.poisson(lam)
    logS = -38 + 0.3*c[:, 0] + 0.05*rng.standard_normal(300)
    S = 10**logS[:, None]
    with torch.no_grad():
        lp = {n: toy_flow.log_prob(c, N, S, n_quad=n).numpy() for n in (8, 32, 64, 512)}
    ## the spline flow's integrand has kinks, so Gauss-Legendre converges only algebraically
    ## (~n^-2 in the worst rows); most rows converge to float32 precision by 8 nodes
    err = {n: np.max(np.abs(lp[n] - lp[512])) for n in (8, 32, 64)}
    assert err[8] > err[32] > err[64]
    assert err[32] < 1e-4 and err[64] < 2e-5
    assert np.median(np.abs(lp[8] - lp[512])) < 1e-5
    ## the analytic joint density of (N, S), S in Hz^-1: Poisson x log-normal
    exact = ss.poisson.logpmf(N, lam) + ss.norm.logpdf(logS, -38 + 0.3*c[:, 0], 0.05) - np.log(S[:, 0]*np.log(10))
    assert abs(np.mean(lp[64] - exact)) < 0.05
    assert np.std(lp[64] - exact) < 0.2


def test_emulator_save_load_reproduces_log_prob(tmp_path, small_set):
    ts = small_set[0]
    em, _ = flows.train_emulator(ts, bands=flows.make_bands(ts.fs, bins_per_band=10), n_epochs=1, progress=False,
                                 flow_kwargs=SMALL_ZUKO)
    N = np.stack([flows.band_view(ts, b)[1] for b in em.bands], axis=1)
    lp = em.log_prob(ts.context[:5], N[:5], ts.psd[:5])
    em.save(tmp_path)
    em2 = flows.BandedFlowEmulator.load(tmp_path)
    assert_array_equal(em2.log_prob(ts.context[:5], N[:5], ts.psd[:5]), lp)
    Ns, Ss = em2.sample(ts.context[:4])
    assert Ns.shape == (4, len(em.bands)) and np.all(np.isfinite(Ss)) and np.all(Ss >= 0)


# =============================================================================
# Validation split by draw, best-validation checkpoints, saved weights
# =============================================================================

def test_validation_split_keeps_each_draws_realizations_together(small_set, monkeypatch):
    ts = small_set[0]
    draws = ts.draw_index
    assert_array_equal(draws, np.arange(72)//3)
    ## without the plan's n_draws and n_real, draws come from the (shared) contexts
    by_context = flows.TrainingSet(ts.context, ts.nres_f, ts.psd, ts.ntot, ts.fbins, {}).draw_index
    assert np.unique(by_context).size == 24 and np.all(by_context.reshape(24, 3) == by_context[::3, None])
    val, trn = flows.split_by_draw(draws, 0.25, np.random.default_rng(0))
    assert_array_equal(np.sort(np.concatenate([val, trn])), np.arange(72))
    assert not set(draws[val]) & set(draws[trn]) and len(set(draws[val])) == 6
    ## train_emulator hands each band its rows' draws
    seen = []
    monkeypatch.setattr(flows, 'train_band_flow', lambda f, c, N, S, draws=None, **kw: seen.append(draws) or {})
    flows.train_emulator(ts, bands=flows.make_bands(ts.fs, bins_per_band=10), flow_kwargs=SMALL_ZUKO)
    assert all(np.array_equal(d, draws) for d in seen) and len(seen) == 3


def scripted_zuko_val(monkeypatch, values):
    '''Make zuko training report the given validation losses, epoch after epoch (log_prob_z gives -loss per row).'''
    it = iter(values)
    monkeypatch.setattr(flows.BandFlow, 'log_prob_z',
                        lambda self, c, z: torch.full((c.shape[0],), -next(it), dtype=torch.float64))


def test_best_validation_weights_are_restored(small_set, monkeypatch):
    ts = small_set[0]
    band = flows.make_bands(ts.fs, bins_per_band=10)[0]
    c, N, S = flows.band_view(ts, band)
    kw = dict(batch_size=16, lr=1e-3, progress=False, draws=ts.draw_index)

    def run(n_epochs, values):
        torch.manual_seed(0)
        flow = flows.BandFlow(band, **SMALL_ZUKO)
        with monkeypatch.context() as m:
            scripted_zuko_val(m, values)
            h = flows.train_band_flow(flow, c, N, S, n_epochs=n_epochs, **kw)
        return flow, h

    flow, h = run(4, [3.0, 1.0, 2.0, 4.0])
    assert h['val'] == [3.0, 1.0, 2.0, 4.0] and h['best_epoch'] == 1 and h['best_val'] == 1.0
    ## the same training stopped after epoch 1 ends where the restored weights are
    ref, _ = run(2, [5.0, 5.0])
    best = flow.flow.state_dict()
    for k, v in best.items():
        assert_allclose(v.numpy(), ref.final_state[k].numpy(), rtol=1e-6, atol=1e-8)
    assert any(not torch.equal(flow.final_state[k], v) for k, v in best.items())


def test_saved_best_and_final_weights(tmp_path, small_set, monkeypatch):
    ts = small_set[0]
    bands = flows.make_bands(ts.fs, bins_per_band=10)
    with monkeypatch.context() as m:
        scripted_zuko_val(m, [2.0, 1.0, 3.0]*len(bands))
        em, hist = flows.train_emulator(ts, bands=bands, flow_kwargs=SMALL_ZUKO, n_epochs=3, batch_size=16,
                                        progress=False)
    assert [h['best_epoch'] for h in hist] == [1]*len(bands)
    N = np.stack([flows.band_view(ts, b)[1] for b in em.bands], axis=1)[:5]
    lp_best = em.log_prob(ts.context[:5], N, ts.psd[:5])
    em.save(tmp_path)
    assert_array_equal(flows.load_emulator(tmp_path).log_prob(ts.context[:5], N, ts.psd[:5]), lp_best)
    lp_final = flows.load_emulator(tmp_path, weights='final').log_prob(ts.context[:5], N, ts.psd[:5])
    for f in em.flows:
        f.flow.load_state_dict(f.final_state)
    assert_array_equal(em.log_prob(ts.context[:5], N, ts.psd[:5]), lp_final)
    assert np.all(lp_final != lp_best)
    ## a v2 save (no floor/slab buffers) loads as the C = 0 transform
    import json
    meta = json.load(open(tmp_path/'emulator.json'))
    meta['format'] = 'pelargir-zuko-v2'
    json.dump(meta, open(tmp_path/'emulator.json', 'w'))
    state = torch.load(tmp_path/'emulator.pt')
    for k in [k for k in state if k.endswith('transform.floor') or k.endswith('transform.slab')]:
        del state[k]
    torch.save(state, tmp_path/'emulator.pt')
    old = flows.load_emulator(tmp_path)
    assert old.floor == 0.0
    assert np.all(np.isfinite(old.log_prob(ts.context[:5], N, ts.psd[:5])))
    ## a save without a format is refused
    meta.pop('format')
    json.dump(meta, open(tmp_path/'emulator.json', 'w'))
    with pytest.raises(ValueError, match="retrain"):
        flows.BandedFlowEmulator.load(tmp_path)


# =============================================================================
# Heterodyning: thresholding on a nominal grid, results on a coarser one
# =============================================================================

## 5 model bins on 0.1-0.6 mHz, each 5 nominal bins of FBINS' 25
COARSE = flows.count_fbins(1e-4, 6e-4, 5)
R = 5


def test_count_fbins_and_the_nominal_grid_behind_a_coarse_one():
    assert_allclose(flows.count_fbins(1e-4, 6e-4, 25), FBINS, rtol=1e-12, atol=0)
    fine, r = flows.thresh_fbins(COARSE, 25)
    assert r == R and fine.size == 26
    ## every model-bin edge is a nominal-bin edge (upper edges fbins + fbin/2; bin 0's is fmin)
    edges = lambda fb: fb + 0.5*(fb[1] - fb[0])
    assert_allclose(edges(fine)[::R], edges(COARSE), rtol=1e-12, atol=0)
    same, r1 = flows.thresh_fbins(COARSE, None)
    assert r1 == 1
    assert_array_equal(same, COARSE)
    assert flows.thresh_fbins(COARSE, 5)[1] == 1
    with pytest.raises(ValueError, match="whole multiple"):
        flows.thresh_fbins(COARSE, 12)
    assert flows.n_bins_thresh_of(COARSE) == 5 and flows.n_bins_thresh_of(COARSE, 25) == 25


def test_heterodyne_keeps_bin_0_and_sums_groups():
    x = np.arange(2*13, dtype=np.float64).reshape(2, 13)
    out = jp.heterodyne(x, 3, np)
    assert out.shape == (2, 5)
    assert_array_equal(out[:, 0], x[:, 0])
    assert_array_equal(out[:, 1:], x[:, 1:].reshape(2, 4, 3).sum(axis=-1))
    assert_array_equal(np.asarray(jp.heterodyne(jnp.asarray(x), 3)), out)
    assert jp.heterodyne(x, 1, np) is x
    with pytest.raises(ValueError, match="groups of 5"):
        jp.heterodyne(x, 5, np)


def test_forward_galaxies_heterodyned_on_device_matches_the_nominal_results():
    edges, Sn, rx = forward_consts()
    consts = (edges, Sn, rx, flows.DURATION, 1/DELF)
    thetas = np.stack([FIDUCIAL]*CHUNK_NS.size)
    key, idx = jax.random.key(6), np.arange(CHUNK_NS.size)
    nres_f, fg, _ = jp.forward_galaxies(key, idx, thetas, CHUNK_NS, 7.0, consts, BOUNDS, K=CHUNK_K)
    nres_c, fg_c, _ = jp.forward_galaxies(key, idx, thetas, CHUNK_NS, 7.0, consts, BOUNDS, K=CHUNK_K, heterodyne_r=R)
    assert nres_c.shape == fg_c.shape == (CHUNK_NS.size, 1 + (FBINS.size - 1)//R)
    assert nres_f.sum() > 0
    assert_array_equal(nres_c, jp.heterodyne(nres_f, R, np))
    ## foreground sums use an atomic segment_sum (~1e-16 run to run)
    assert_allclose(fg_c, jp.heterodyne(fg, R, np), rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="groups of 4"):
        jp.forward_galaxies(key, idx, thetas, CHUNK_NS, 7.0, consts, BOUNDS, K=CHUNK_K, heterodyne_r=4)


def test_heterodyned_training_set_is_the_nominal_one_summed_and_averaged(tmp_path, cheap_lambda):
    fine = flows.thresh_fbins(COARSE, 25)[0]
    ts_f = flows.draw_training_set(8, 2, fine, seed=11, progress=False)
    ts_c = flows.draw_training_set(8, 2, COARSE, seed=11, progress=False, n_bins_thresh=25)
    assert ts_c.nres_f.shape == ts_c.psd.shape == (16, 5)
    assert ts_f.meta['n_bins_thresh'] == 25 and ts_c.meta['n_bins_thresh'] == 25
    assert_array_equal(ts_c.context, ts_f.context)
    assert_array_equal(ts_c.ntot, ts_f.ntot)
    ## N_res summed and S_gw averaged over each model bin's nominal bins
    assert_array_equal(ts_c.nres_f, ts_f.nres_f.reshape(16, 5, R).sum(axis=-1))
    assert_allclose(ts_c.psd, ts_f.psd.reshape(16, 5, R).mean(axis=-1), rtol=1e-12, atol=0)
    assert_array_equal(ts_c.fbins, COARSE)

    ## a resumable run refuses a chunk_dir made on another nominal grid
    kw = dict(progress=False, chunk_dir=tmp_path/"run")
    flows.draw_training_set(8, 2, COARSE, seed=11, n_bins_thresh=25, **kw)
    with pytest.raises(ValueError, match="different settings"):
        flows.draw_training_set(8, 2, COARSE, seed=11, **kw)


def test_plans_from_before_heterodyning_resume_as_unheterodyned(tmp_path, cheap_lambda):
    kw = dict(progress=False, chunk_dir=tmp_path/"run")
    full = flows.draw_training_set(6, 2, COARSE, seed=12, **kw)
    ## rewrite the plan without n_bins_thresh, as runs before heterodyning saved it
    plan = dict(np.load(tmp_path/"run"/"plan.npz"))
    del plan['n_bins_thresh']
    np.savez(tmp_path/"run"/"plan.npz", **plan)
    again = flows.draw_training_set(6, 2, COARSE, seed=12, **kw)
    assert again.meta['simulated_galaxies'] == 0
    assert_array_equal(again.nres_f, full.nres_f)
    with pytest.raises(ValueError, match="different settings"):
        flows.draw_training_set(6, 2, COARSE, seed=12, n_bins_thresh=25, **kw)


def test_emulators_keep_their_nominal_bin_count(tmp_path, small_set):
    ts = small_set[0]
    ts = flows.TrainingSet(ts.context, ts.nres_f, ts.psd, ts.ntot, ts.fbins, dict(ts.meta, n_bins_thresh=50))
    em, _ = flows.train_emulator(ts, bands=flows.make_bands(ts.fs, bins_per_band=10), n_epochs=1, progress=False,
                                 flow_kwargs=SMALL_ZUKO)
    assert em.n_bins_thresh == 50
    em.save(tmp_path)
    assert flows.BandedFlowEmulator.load(tmp_path).n_bins_thresh == 50
    ## saves from before heterodyning have none
    import json
    meta = json.load(open(tmp_path/'emulator.json'))
    del meta['n_bins_thresh']
    json.dump(meta, open(tmp_path/'emulator.json', 'w'))
    assert flows.BandedFlowEmulator.load(tmp_path).n_bins_thresh is None


# =============================================================================
# Training-set plots
# =============================================================================

def test_training_set_plots_are_written_with_few_draws_and_zeros(tmp_path, small_set):
    from pelargir.scripts import make_training_set_plots as plots
    ts = small_set[0]
    psd = ts.psd.copy()
    psd[:, -3:] = 0.0                       ## zero-foreground bins sit on the floor
    rows = np.flatnonzero(ts.draw_index < 4)
    few = flows.TrainingSet(ts.context[rows], ts.nres_f[rows], psd[rows], ts.ntot[rows], ts.fbins,
                            dict(ts.meta, n_draws=4))
    paths = plots.make_plots(few, str(tmp_path/"plots"), seed=1)
    assert [os.path.basename(p) for p in paths] == ['spec_range.png', 'spec_draws.png', 'nres_range.png',
                                                     'nres_draws.png', 'fiducial_sgw.png', 'fiducial_nres.png']
    assert all(os.path.getsize(p) > 0 for p in paths)
    assert plots.default_plot_dir('/a/b/train.npz') == '/a/b/train_plots'
    ## the standalone script on a saved set
    few.save(tmp_path/"few.npz")
    plots.cli([str(tmp_path/"few.npz"), '--clip_val', '1e-42', '-q'])
    for name in ('spec_range', 'spec_draws', 'nres_range', 'nres_draws', 'fiducial_sgw', 'fiducial_nres'):
        assert os.path.getsize(tmp_path/"few_plots"/(name + ".png")) > 0


def test_nearest_draw_measures_distance_in_hyperprior_stds():
    from pelargir.scripts import make_training_set_plots as plots
    scale = np.array([flows.HYPERPRIOR[k].std() for k in flows.CONTEXT_NAMES])
    fid = plots.FIDUCIAL_CONTEXT
    ## draw 7 sits just off the fiducial point; the others are 1 prior std away in a single dimension
    ctx = np.stack([fid + 0.1*scale] + [fid + np.eye(8)[i]*scale for i in range(8)])
    draws = np.array([7, 0, 1, 2, 3, 4, 5, 6, 8])
    assert plots.nearest_draw(np.repeat(ctx, 2, axis=0), np.repeat(draws, 2)) == 7
    ## 1 std in rho_thresh beats 1.5 std in m_mu, though m_mu's raw offset (0.39) is far smaller than rho's (~1.9)
    ctx = np.stack([fid + 1.5*np.eye(8)[0]*scale, fid + np.eye(8)[6]*scale])
    assert plots.nearest_draw(ctx, np.array([0, 1])) == 1
