"""
Tests for the flow toy-model inference layer (flow_inference.py): the toy dataset, the JAX hyperprior,
each log-posterior term against an independent reference (in y = log10(S_gw + C), with the v2
C = 0 posterior as the formula in log10 S_gw), zero-foreground bins in and below the slab (top log10 C for
'offset', log10(C + S_cut) for 'offset-cutoff'), gradients against finite differences, and batching. Uses a small toy dataset and a small randomized flax flow (not a trained
production flow).
"""
import os

os.environ.setdefault("PELARGIR_BACKEND", "numpy")

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

pytest.importorskip("flax")
pytest.importorskip("distrax")

from pelargir import backend
jax = backend.import_jax()
import jax.numpy as jnp
from flax import nnx

from pelargir.flows import data as fd
from pelargir.flows import flax_base as ff
from pelargir.inference import flow_inference as fi
from pelargir.inference import jax_likelihood as jl

from conftest import FBINS, LAMBDA, near_truth_points as near_truth

# =============================================================================
# Toy dataset
# =============================================================================

def test_toy_data_is_consistent_reproducible_and_round_trips(toy, tmp_path):
    assert_allclose(toy.data_psd, toy.truth_S + toy.noise_psd, rtol=1e-15)
    assert np.all(toy.truth_S > 0)
    ## the fixed state is every resolved binary in a modelled bin (bin 0 excluded)
    assert toy.theta_res.shape == (toy.nres_f.sum(), 4)
    consts, _ = fd._forward_consts(FBINS)
    A, f = (np.asarray(x) for x in fi.jp.amp_freq(jnp.asarray(toy.theta_res.T)))
    k = np.digitize(f, consts[0])
    assert np.all((k >= 1) & (k < FBINS.size))
    assert_array_equal(np.bincount(k - 1, minlength=toy.fs.size), toy.nres_f)
    assert_array_equal(toy.truth_theta, list(fi.FIDUCIAL) + [7.0, np.log10(LAMBDA)])
    again = fi.simulate_toy_data(fi.FIDUCIAL, 7.0, LAMBDA, FBINS, seed=3)
    assert_array_equal(again.nres_f, toy.nres_f)
    assert_array_equal(again.theta_res, toy.theta_res)
    assert_allclose(again.truth_S, toy.truth_S, rtol=1e-12)
    toy.save(tmp_path/"toy.npz")
    loaded = fi.ToyData.load(tmp_path/"toy.npz")
    for name in ('fbins', 'data_psd', 'noise_psd', 'nres_f', 'theta_res', 'truth_theta', 'truth_S'):
        assert_array_equal(getattr(loaded, name), getattr(toy, name))
    assert loaded.sigma == toy.sigma and loaded.meta == toy.meta


def test_toy_spectral_plot_is_written(toy, tmp_path):
    from pelargir.scripts import make_flow_toy_data
    make_flow_toy_data.plot_toy_spec(str(tmp_path/"toy_spec.png"), toy)
    assert os.path.getsize(tmp_path/"toy_spec.png") > 0
    ## zero-foreground bins sit on the floor line
    zeros = fi.ToyData(**dict(vars(toy), truth_S=np.where(np.arange(toy.fs.size) >= toy.fs.size - 3, 0.0, toy.truth_S)))
    make_flow_toy_data.plot_toy_spec(str(tmp_path/"zeros.png"), zeros)
    assert os.path.getsize(tmp_path/"zeros.png") > 0


def test_toy_truth_from_args():
    '''make_flow_toy_data's truth: the defaults (Table 1, rho 7, lambda_tot 1e6), all eight from --params, a single
    option over the defaults, and usage errors for --params with a single option or with the wrong count.'''
    from pelargir.scripts.make_flow_toy_data import parse_args
    assert parse_args(['out.npz']).truth == (fi.FIDUCIAL, 7.0, 1e6)
    vals = (0.5, 0.2, 4.0, 0.6, 0.4, 0.8, 8.0, 2e6)
    assert parse_args(['out.npz', '--params', ','.join(map(str, vals))]).truth == (vals[:6], 8.0, 2e6)
    assert parse_args(['out.npz', '--m_mu', '0.3']).truth == ((0.3,) + fi.FIDUCIAL[1:], 7.0, 1e6)
    assert parse_args(['out.npz', '--lambda_tot', '3e6', '--rho', '9']).truth == (fi.FIDUCIAL, 9.0, 3e6)
    for bad in (['--params', ','.join(map(str, vals)), '--rho', '8'], ['--params', ','.join(map(str, vals[:7]))],
                ['--params', 'a,b,c,d,e,f,g,h']):
        with pytest.raises(SystemExit):
            parse_args(['out.npz'] + bad)


def test_heterodyned_toy_data_is_the_nominal_galaxy_summed_averaged_and_collated():
    r = 5
    fine = fd.thresh_fbins(FBINS, 5*(FBINS.size - 1))[0]
    nom = fi.simulate_toy_data(fi.FIDUCIAL, 7.0, LAMBDA, fine, seed=3)
    het = fi.simulate_toy_data(fi.FIDUCIAL, 7.0, LAMBDA, FBINS, seed=3, n_bins_thresh=fine.size - 1)
    n = FBINS.size - 1
    assert het.meta['n_bins_thresh'] == 5*n and nom.meta['n_bins_thresh'] == 5*n
    assert het.meta['N_tot'] == nom.meta['N_tot'] and het.nres_f.sum() > 0
    ## N_res summed, S_gw and S_n averaged over each model bin's nominal bins
    assert_array_equal(het.nres_f, nom.nres_f.reshape(n, r).sum(axis=-1))
    assert_allclose(het.truth_S, nom.truth_S.reshape(n, r).mean(axis=-1), rtol=1e-12, atol=0)
    assert_allclose(het.noise_psd, nom.noise_psd.reshape(n, r).mean(axis=-1), rtol=1e-12, atol=0)
    assert_allclose(het.data_psd, het.truth_S + het.noise_psd, rtol=1e-15)
    ## the same resolved binaries, collated by model bin: nres_f[j] consecutive rows per bin j
    assert_array_equal(np.sort(het.theta_res, axis=0), np.sort(nom.theta_res, axis=0))
    consts, _ = fd._forward_consts(FBINS)
    f = np.asarray(fi.jp.amp_freq(jnp.asarray(het.theta_res.T))[1])
    k = np.digitize(f, consts[0])
    assert np.all(np.diff(k) >= 0)
    assert_array_equal(np.bincount(k - 1, minlength=n), het.nres_f)


def test_toy_population_rebuilds_the_dataset_galaxy_or_draws_a_new_one(toy, caplog):
    '''toy_population rebuilds simulate_toy_data's galaxy from the seed (N_tot binaries holding every resolved one);
    without the seed it draws a new realization of the true population (with a warning), of size N_tot if the
    meta has it and Poisson(lambda_tot) otherwise.'''
    import dataclasses
    import logging
    bounds = fd._forward_consts(FBINS)[1]
    m_min, m_max, a_min, a_max, _ = bounds
    theta_all, exact = fi.toy_population(toy, bounds)
    assert exact and theta_all.shape == (toy.meta['N_tot'], 4)
    assert np.all(np.isin(toy.theta_res, theta_all))
    no_seed = dataclasses.replace(toy, meta={k: v for k, v in toy.meta.items() if k != 'seed'})
    with caplog.at_level(logging.WARNING, logger='pelargir'):
        new, exact = fi.toy_population(no_seed, bounds, seed=1)
    assert not exact and new.shape == (toy.meta['N_tot'], 4) and 'new realization' in caplog.text
    assert not np.all(np.isin(toy.theta_res[:, 0], new[:, 0]))
    assert np.all((new[:, :2] >= m_min) & (new[:, :2] <= m_max)) and np.all((new[:, 3] >= a_min) & (new[:, 3] <= a_max))
    no_meta = dataclasses.replace(toy, meta={})
    new, exact = fi.toy_population(no_meta, bounds, seed=1)
    assert not exact and new.shape[0] != toy.meta['N_tot'] and abs(new.shape[0] - LAMBDA) < 5*np.sqrt(LAMBDA)


def test_posterior_needs_the_emulators_nominal_grid(toy, post):
    het = fi.ToyData(toy.fbins, toy.data_psd, toy.sigma, toy.noise_psd, toy.nres_f, toy.theta_res, toy.truth_theta,
                     toy.truth_S, dict(toy.meta, n_bins_thresh=5*(FBINS.size - 1)))
    with pytest.raises(ValueError, match="nominal bins"):
        fi.FlowPosterior(post.emulator, het)
    ## an emulator saved before heterodyning (None) matches unheterodyned data
    assert post.emulator.n_bins_thresh is None and toy.meta['n_bins_thresh'] == FBINS.size - 1
    post.emulator.n_bins_thresh = 5*(FBINS.size - 1)
    try:
        fi.FlowPosterior(post.emulator, het)
    finally:
        post.emulator.n_bins_thresh = None


# =============================================================================
# Terms against references
# =============================================================================

def test_log_hyperprior_matches_scipy():
    rng = np.random.default_rng(2)
    theta = fd.sample_context(rng, 200)
    ## rows outside the support, one parameter at a time
    out = np.repeat(theta[:1], 4, axis=0)
    out[0, 0], out[1, 1], out[2, 6], out[3, 7] = 1.2, -0.1, 0.5, 8.0
    theta = np.concatenate([theta, out])
    ref = sum(fd.HYPERPRIOR[k].logpdf(theta[:, j]) for j, k in enumerate(fd.CONTEXT_NAMES))
    lp = np.asarray(fi.log_hyperprior(jnp.asarray(theta)))
    assert np.all(np.isneginf(lp[-4:])) and np.all(np.isneginf(ref[-4:]))
    assert_allclose(lp[:-4], ref[:-4], rtol=1e-12)


@pytest.mark.parametrize("which", ["post", "post_cut"])
def test_terms_match_independent_references(which, toy, request):
    post = request.getfixturevalue(which)
    assert post.floor == fd.NOISE_FLOOR and post.cutoff_frac == (fd.CUTOFF_FRAC if which == 'post_cut' else 0.0)
    th, y = near_truth(post, 6)
    t = {k: np.asarray(v) for k, v in post.terms(th, y).items()}
    S = fd.unshift(y, post.floor, cutoff_frac=post.cutoff_frac)
    em = post.emulator
    ## flow density of the observed counts and S_gw, plus the Jacobian of y = log10(S_gw + C)
    flow = em.log_prob(th, toy.N_bands(em.bands), S) + np.sum(np.log((S + post.floor)*np.log(10)), axis=1)
    assert_allclose(t['flow'], flow, rtol=1e-10)
    data = -np.sum((np.log(toy.data_psd) - np.log(S + toy.noise_psd))**2, axis=1)/(2*toy.sigma**2)
    assert_allclose(t['data'], data, rtol=1e-12)
    assert_allclose(t['prior'], np.asarray(fi.log_hyperprior(jnp.asarray(th))), rtol=1e-12)
    assert_allclose(np.asarray(post.ln_post(th, y)), t['prior'] + t['flow'] + t['data'] + t['res'], rtol=1e-12)

    ## the step version is jax_likelihood.res_ln_like with one realization
    consts, bounds = fd._forward_consts(FBINS)
    edges, noise, rx = consts[:3]
    step = np.asarray(post.terms(th, y, width=None)['res'])
    for i in range(th.shape[0]):
        ref = jl.res_ln_like(jnp.asarray(toy.theta_res), jnp.asarray(th[i:i+1, :6]), jnp.asarray(S[i])[:, None, None],
                             jnp.asarray(noise), jnp.asarray(rx), jnp.asarray(edges), fd.DURATION, th[i, 6], bounds)
        assert_allclose(step[i], float(ref[0]), rtol=1e-12)
    ## the smoothed term approaches the step as the width shrinks, from below
    gaps = [np.max(np.abs(np.asarray(post.terms(th, y, width=w)['res']) - step)) for w in (0.3, 0.03, 0.003)]
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-2
    assert np.all(np.asarray(post.terms(th, y, width=0.1)['res']) <= step + 1e-12)


def test_v2_posterior_is_the_log10_S_formula(post_v2, toy):
    '''With C = 0 the latent is log10 S_gw, and the flow term is the density of S_gw times its Jacobian.'''
    assert post_v2.floor == 0.0
    th, y = near_truth(post_v2, 6)
    t = {k: np.asarray(v) for k, v in post_v2.terms(th, y).items()}
    S = 10**y
    em = post_v2.emulator
    flow = em.log_prob(th, toy.N_bands(em.bands), S) + np.sum(np.log(S*np.log(10)), axis=1)
    assert_allclose(t['flow'], flow, rtol=1e-12)
    data = -np.sum((np.log(toy.data_psd) - np.log(S + toy.noise_psd))**2, axis=1)/(2*toy.sigma**2)
    assert_allclose(t['data'], data, rtol=1e-12)
    assert_allclose(np.asarray(post_v2.truth[1]), np.log10(toy.truth_S)[None], rtol=1e-15)
    assert_allclose(post_v2.data_spectrum(), np.log10(toy.data_psd - toy.noise_psd), rtol=1e-12)


@pytest.mark.parametrize("which", ["post", "post_cut"])
def test_bins_below_log10_C_are_zero_foreground(which, toy, request):
    '''y at or below the slab top x_top is S_gw = 0: the data and resolved terms stop depending on it, and ln_post
    stays smooth there.'''
    post = request.getfixturevalue(which)
    th, y = near_truth(post, 1)
    lc = fd.slab_top(post.floor, post.cutoff_frac)
    ## the highest-frequency bins, where the toy's resolved binaries are rare, pushed into and under the slab
    ys = np.repeat(y, 3, axis=0)
    ys[0, -3:] = lc - 0.1
    ys[1, -3:] = lc - 0.3
    ys[2, -3:] = lc - 2.0
    th3 = np.repeat(th, 3, axis=0)
    t = {k: np.asarray(v) for k, v in post.terms(th3, ys).items()}
    S0 = fd.unshift(ys, post.floor, cutoff_frac=post.cutoff_frac)
    assert np.all(S0[:, -3:] == 0)
    for k in ('data', 'res'):
        assert_allclose(t[k], t[k][0], rtol=1e-13)
    data = -np.sum((np.log(toy.data_psd) - np.log(S0[0] + toy.noise_psd))**2)/(2*toy.sigma**2)
    assert_allclose(t['data'][0], data, rtol=1e-12)
    ## the flow still prices the y below log10 C (that is how P(S_gw = 0) enters), and everything is finite
    assert np.all(np.isfinite(t['flow'])) and len(set(np.round(t['flow'], 8))) == 3
    v, (g_th, g_y) = post.value_and_grad(th3[1], ys[1])
    assert np.isfinite(float(v)) and np.all(np.isfinite(np.asarray(g_th))) and np.all(np.isfinite(np.asarray(g_y)))
    ## below log10 C only the flow term depends on y
    _, g_dr = jax.value_and_grad(lambda yy: fi._ln_data_res(post.consts, jnp.asarray(th3[1:2]), yy[None],
                                                            post.width)[0])(jnp.asarray(ys[1]))
    assert np.all(np.asarray(g_dr)[-3:] == 0) and np.any(np.asarray(g_dr)[:-3] != 0)


def test_truth_and_data_spectrum_in_y(post, toy):
    assert_allclose(np.asarray(post.truth[1])[0], np.log10(toy.truth_S + post.floor), rtol=1e-15)
    assert_allclose(post.data_spectrum(), np.log10(np.maximum(toy.data_psd - toy.noise_psd, 0) + post.floor),
                    rtol=1e-12)
    ## where the data sit at the noise (no foreground), the start spectrum is log10 C, i.e. S_gw = 0
    import dataclasses
    quiet = dataclasses.replace(toy, data_psd=np.where(np.arange(toy.fs.size) >= 8, toy.noise_psd, toy.data_psd))
    yq = fi.FlowPosterior(post.emulator, quiet).data_spectrum()
    assert_allclose(yq[8:], np.log10(post.floor), rtol=1e-15)
    assert np.all(fd.unshift(yq[8:], post.floor) == 0)


def test_outside_the_prior_the_posterior_is_minus_infinity(post):
    th, y = near_truth(post, 2)
    th[0, 1] = -0.05     ## m_sigma < 0
    th[1, 6] = 0.5       ## rho_thresh below RHO_MIN
    assert np.all(np.isneginf(np.asarray(post.ln_post(th, y))))


# =============================================================================
# Gradients and batching
# =============================================================================

@pytest.mark.parametrize("which", ["post", "post_cut"])
def test_gradient_matches_central_differences(which, request):
    post = request.getfixturevalue(which)
    th, y = near_truth(post, 1)
    ## away from the slab top, where S_gw jumps for 'offset-cutoff'
    assert np.all(y > fd.slab_top(post.floor, post.cutoff_frac) + 1e-3)
    _, (g_th, g_y) = post.value_and_grad(th[0], y[0])
    x0 = np.concatenate([th[0], y[0]])
    h = np.concatenate([1e-6*np.maximum(np.abs(th[0]), 1e-2), np.full(y.shape[1], 1e-6)])
    X = np.concatenate([x0 + np.diag(h), x0 - np.diag(h)])
    lp = np.asarray(post.ln_post(X[:, :8], X[:, 8:]))
    fd_grad = (lp[:x0.size] - lp[x0.size:])/(2*h)
    ad = np.concatenate([np.asarray(g_th), np.asarray(g_y)])
    assert np.all(np.isfinite(ad)) and np.any(ad[:8] != 0)
    ## errors relative to the largest component (some components are near zero)
    assert np.max(np.abs(ad - fd_grad)) < 1e-5*np.max(np.abs(ad))


def test_batched_rows_match_single_rows(post):
    th, y = near_truth(post, 5)
    batch = np.asarray(post.ln_post(th, y))
    single = [float(post.ln_post(th[i:i+1], y[i:i+1])[0]) for i in range(5)]
    assert_allclose(batch, single, rtol=1e-12)
    v, _ = post.value_and_grad(th[2], y[2])
    assert_allclose(float(v), batch[2], rtol=1e-12)


def test_spectrum_plots_handle_zero_foreground_bins(post, toy, tmp_path):
    '''plot_spectrum (in S_gw) and plot_spectrum_x run with posterior zeros and zero-truth bins, and write their PNGs.'''
    import matplotlib
    matplotlib.use('Agg')
    from pelargir import plotting
    rng = np.random.default_rng(4)
    th, y = near_truth(post, 300)
    y[:150, -3:] = np.log10(post.floor) - 0.3*rng.uniform(size=(150, 3))
    S = fd.unshift(y, post.floor)
    truth_S = toy.truth_S.copy()
    truth_S[-2:] = 0.0
    plotting.plot_spectrum(tmp_path/'spectrum.png', toy.fs, S, truth_S, toy.data_psd, toy.noise_psd)
    plotting.plot_spectrum_x(tmp_path/'spectrum_x.png', toy.fs, y, fd.log10_shifted(truth_S, post.floor), post.floor)
    assert (tmp_path/'spectrum.png').stat().st_size > 0 and (tmp_path/'spectrum_x.png').stat().st_size > 0
    ## the 'offset-cutoff' labels and slab
    s_cut = fd.CUTOFF_FRAC*post.floor
    plotting.plot_spectrum(tmp_path/'spectrum_cut.png', toy.fs, S, np.where(np.arange(toy.fs.size) == 7, 0.5*s_cut,
                                                                            truth_S), toy.data_psd, toy.noise_psd, s_cut)
    plotting.plot_spectrum_x(tmp_path/'spectrum_x_cut.png', toy.fs, y, fd.log10_shifted(truth_S, post.floor), post.floor,
                             fd.CUTOFF_FRAC)
    assert (tmp_path/'spectrum_cut.png').stat().st_size > 0 and (tmp_path/'spectrum_x_cut.png').stat().st_size > 0
    s = fi.spectrum_summary(S, truth_S)
    assert s['zero_truth_bins'] == 2 and 0.4 < s['p_zero_at_zero_truth'] <= 0.6


@pytest.mark.parametrize('sampler', ['eryn', 'nuts'])
def test_make_run_plots_writes_every_png(sampler, post, toy, tmp_path):
    '''plot_flow_run.make_run_plots writes all nine end-of-run plots from an Eryn or a NUTS result built from
    near-truth draws (two chains or walkers of ten).'''
    import matplotlib
    matplotlib.use('Agg')
    from pelargir.scripts.plot_flow_run import make_run_plots
    th, y = near_truth(post, 20)
    S = fd.unshift(y, post.floor)
    if sampler == 'eryn':
        pytest.importorskip("eryn")
        from pelargir.inference.flow_eryn import ErynResult
        ## (steps, walkers) chains; two temperatures with the same T = 1 values
        ln_like = np.asarray(post.ln_like(th, y)).reshape(10, 2)
        ln_prior = np.asarray(fi.log_hyperprior(th)).reshape(10, 2)
        res = ErynResult(th.reshape(10, 2, 8), y.reshape(10, 2, -1), np.stack([ln_like]*2, axis=1),
                         np.stack([ln_prior]*2, axis=1), np.ones((10, 2)), dict(settings=dict(tempering='flow_prior')),
                         S.reshape(10, 2, -1))
    else:
        pytest.importorskip("numpyro")
        from pelargir.inference.flow_hmc import HMCResult
        res = HMCResult(th.reshape(2, 10, 8), y.reshape(2, 10, -1), {}, {}, S.reshape(2, 10, -1))
    make_run_plots(str(tmp_path), res, toy, post)
    for name in ('corner', 'trace', 'spectrum', 'spectrum_x', 'loglike', 'spectral_draws', 'Nres_hist',
                 'astro_distributions', 'data_spectrum'):
        assert (tmp_path/(name + '.png')).stat().st_size > 0


def test_astro_posterior_plot_without_the_full_population(post, toy, tmp_path):
    '''plot_astro_posterior also runs without theta_all (curves on the prior-bound grids).'''
    import matplotlib
    matplotlib.use('Agg')
    from pelargir import plotting
    th, _ = near_truth(post, 20)
    plotting.plot_astro_posterior(tmp_path/'astro.png', th, toy.theta_res, post.consts.bounds, n_draws=15)
    assert (tmp_path/'astro.png').stat().st_size > 0


def test_offset_cutoff_slab_top_is_the_zero_threshold(post, post_cut, toy):
    '''
    For 'offset-cutoff' S_gw = 0 up to x_top = log10(C + S_cut), not log10 C: y in (log10 C, x_top] gives the same data
    and resolved terms as y deep in the slab, y just above x_top gives S_gw just above S_cut (the jump the flow was
    trained with), and ln_post is finite on both sides. The 'offset' posterior reads the same y as S_gw > 0.
    '''
    assert post_cut.emulator.zero_handling == 'offset-cutoff' and post_cut.consts.cutoff_frac == fd.CUTOFF_FRAC
    th, y = near_truth(post_cut, 1)
    lc, top = np.log10(fd.NOISE_FLOOR), fd.slab_top(fd.NOISE_FLOOR, fd.CUTOFF_FRAC)
    s_cut = fd.CUTOFF_FRAC*fd.NOISE_FLOOR
    ys = np.repeat(y, 4, axis=0)
    ys[0, -3:] = lc - 1.0                   ## deep in the slab
    ys[1, -3:] = 0.5*(lc + top)             ## between log10 C and x_top: S_gw = 0 only with the cutoff
    ys[2, -3:] = top                        ## the slab top itself
    ys[3, -3:] = top + 1e-6                 ## just above it
    th4 = np.repeat(th, 4, axis=0)
    S = fd.unshift(ys, fd.NOISE_FLOOR, cutoff_frac=fd.CUTOFF_FRAC)
    assert np.all(S[:3, -3:] == 0) and np.all(S[3, -3:] > s_cut) and np.all(S[3, -3:] < 1.001*s_cut)
    t = {k: np.asarray(v) for k, v in post_cut.terms(th4, ys).items()}
    for k in ('data', 'res'):
        assert_allclose(t[k][:3], t[k][0], rtol=1e-13)
    ## the data term steps at x_top by the small jump from S_gw = 0 to S_cut (the resolved term only where those bins
    ## hold resolved binaries, which these rarely do)
    assert t['data'][3] != t['data'][0] and abs(t['data'][3] - t['data'][0]) < 1.0
    assert abs(t['res'][3] - t['res'][0]) < 1.0
    assert np.all(np.isfinite(np.asarray(post_cut.ln_post(th4, ys))))
    ## the 'offset' posterior's threshold is log10 C: the same y between log10 C and x_top is S_gw > 0 there
    t_off = {k: np.asarray(v) for k, v in post.terms(th4[:2], ys[:2]).items()}
    assert t_off['data'][1] != t_off['data'][0]


def test_spectrum_summary_counts_truth_below_the_cutoff_as_zero():
    '''With s_cut, true S_gw in (0, S_cut] is a zero-foreground bin, compared as 0 (the posterior is 0 or above S_cut).'''
    s_cut = fd.CUTOFF_FRAC*fd.NOISE_FLOOR
    truth = np.array([1e-38, 0.0, 0.5*s_cut, 1e-40])
    S = np.tile(truth, (100, 1))
    S[:, 2] = 0.0                            ## the posterior at a sub-cutoff truth is exactly 0
    S[:50, 3] = 0.0
    s = fi.spectrum_summary(S, truth, s_cut)
    assert s['zero_truth_bins'] == 2 and s['p_zero_at_zero_truth'] == 1.0 and s['truth_in_90_fraction'] == 1.0
    assert_allclose(s['p_zero_max_at_nonzero_truth'], 0.5)
    ## without the cutoff the sub-cutoff truth is a nonzero bin that the all-zero posterior misses
    s0 = fi.spectrum_summary(S, truth)
    assert s0['zero_truth_bins'] == 1 and s0['truth_in_90_fraction'] == 0.75 and s0['p_zero_max_at_nonzero_truth'] == 1.0
