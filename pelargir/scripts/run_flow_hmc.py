"""
Joint NUTS (numpyro) on the flow toy-model posterior: the eight context parameters and y = log10(S_gw + C)
in every modelled bin (S_gw = flows.data.unshift(y) recorded as a deterministic site: 0 at or below the slab top
log10(C + S_cut)), given the dataset's fixed resolved-GB state (flow_hmc.run_nuts).

Writes to outdir: samples.npz (flow_hmc.HMCResult); summary.json (per-parameter R-hat, ESS, 90%
intervals and whether they contain the truth, divergences, tree depths, step sizes, timings, and the
quadrature error of the chosen n_quad on posterior draws, and the S_gw summary: truth coverage and
P(S_gw = 0)); corner.png, trace.png, spectrum.png (S_gw: quantiles, P(S_gw = 0) per bin, residual in
noise units) and spectrum_x.png (x - x_true, x = log10(S_gw + C)); loglike.png (ln L = flow + data + resolved terms
per chain), spectral_draws.png (posterior S_gw + S_n draws over the data, coloured by ln L), Nres_hist.png (posterior
predictive total N_res, one emulator draw at each of up to 2000 posterior contexts, against the observed count),
astro_distributions.png (posterior conditional m_1, m_2, d_L, a over the resolved binaries) and data_spectrum.png
(the dataset, as make_flow_toy_data plots it). For 'offset-cutoff' emulators S_gw = 0
means S_gw <= S_cut = cutoff_frac*C: true S_gw <= S_cut counts as 0, and the summary and plots read P(S_gw <= S_cut).
--time_only K instead times K warmup iterations (against 2, to remove compile time) and projects the
full run's cost.

Usage
-----
    python -m pelargir.scripts.run_flow_hmc emulator_dir data.npz outdir [--n_quad 8] [--width 0.1]
           [--chains 4] [--warmup 500] [--samples 500] [--init map|prior|truth] [--diag]
           [--target_accept 0.8] [--max_tree_depth 10] [--seed 0] [--time_only K]
"""
import os
import json
import logging
import argparse

from pelargir.log_utils import add_verbosity_args, setup_logging, timed, progress_bar

logger = logging.getLogger('pelargir.scripts.run_flow_hmc')


def main(args):
    '''

    Run NUTS (or time its warmup) and write the results.

    Arguments
    ------------------------------
    args : argparse.Namespace
    	Parsed arguments (see cli).

    Returns
    ------------------------------
    None

    '''
    ## JAX's default allocator: unlike the forward-model scripts, NUTS runs one compiled program, and under
    ## the 'platform' allocator numpyro's initialization ran out of GPU memory (8-byte allocations failing
    ## with a 0.7 GiB peak) on an 8 GB RTX 4070
    setup_logging(args.verbose, args.quiet)
    from pelargir import backend
    backend.set_backend('jax')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from pelargir.flows import data as fd
    from pelargir.inference import flow_inference as fi
    from pelargir.inference import flow_hmc as fh
    from pelargir.plotting import (plot_corner, plot_trace, plot_spectrum, plot_spectrum_x, plot_loglike,
                                   plot_spectral_draws, plot_nres_predictive, plot_astro_posterior)
    from pelargir.scripts.make_flow_toy_data import plot_toy_spec
    from pelargir.utils import set_style
    set_style()
    os.makedirs(args.outdir, exist_ok=True)

    with timed(logger, f"loading the emulator from {args.emulator}"):
        em = fd.load_emulator(args.emulator)
    data = fi.ToyData.load(args.data)
    post = fi.FlowPosterior(em, data, width=args.width, n_quad=args.n_quad)
    logger.info("posterior: %d bins in %d bands, %d resolved binaries, n_quad %d, width %g; data %s", data.fs.size,
                len(em.bands), data.theta_res.shape[0], args.n_quad, args.width, args.data)
    nuts = dict(num_chains=args.chains, init=args.init, seed=args.seed, dense_mass=not args.diag,
                target_accept_prob=args.target_accept, max_tree_depth=args.max_tree_depth)

    if args.time_only:
        ## two warmup lengths, so the sampler's compile time cancels
        with timed(logger, "time_only: 2 warmup iterations (compiles everything)"):
            t_short, _ = fh.time_warmup(post, 2, **nuts)
        with timed(logger, f"time_only: {args.time_only} warmup iterations"):
            t_long, steps = fh.time_warmup(post, args.time_only, **nuts)
        per_iter = (t_long - t_short)/(args.time_only - 2)
        n_iter = args.warmup + args.samples
        print("{} warmup iterations x {} chains: {:.2f} s per iteration (all chains), {:.1f} gradients per chain per "
              "iteration (max {}), {:.1f} ms per gradient batch; compile ~{:.0f} s. Projected {} + {}: ~{:.0f} min "
              "(early warmup takes more steps than sampling, so this is pessimistic)".format(
                  args.time_only, args.chains, per_iter, steps.mean(), steps.max(),
                  1e3*per_iter/max(steps.mean(), 1), t_short, args.warmup, args.samples, n_iter*per_iter/60),
              flush=True)
        return

    res = fh.run_nuts(post, num_warmup=args.warmup, num_samples=args.samples, progress=True, **nuts)
    res.save(os.path.join(args.outdir, 'samples.npz'))
    logger.info("saved %s", os.path.join(args.outdir, 'samples.npz'))
    C, D, _ = res.theta.shape
    flat_th, flat_y = res.theta.reshape(C*D, 8), res.y.reshape(C*D, -1)
    ## S_gw from the model's deterministic site (max(10**y - C, 0))
    flat_S = res.S.reshape(C*D, -1)
    ln_post = np.concatenate([np.asarray(post.ln_post(flat_th[i:i+256], flat_y[i:i+256]))
                              for i in progress_bar(range(0, C*D, 256), desc='ln_post of the draws', unit='batch',
                                                    leave=False)]).reshape(C, D)

    ## per-parameter diagnostics, and whether each 90% interval holds the truth
    names, truth = fd.CONTEXT_NAMES, data.truth_theta
    summ = res.meta['summary']
    params = {}
    for j, n in enumerate(names):
        s = summ[n]
        lo, hi = np.percentile(res.theta[:, :, j], [5, 95])
        params[n] = dict(truth=float(truth[j]), mean=s['mean'], std=s['std'], r_hat=s['r_hat'], n_eff=s['n_eff'],
                         q05=float(lo), q95=float(hi), truth_in_90=bool(lo <= truth[j] <= hi))
    ## R-hat and ESS of S_gw (NaN in bins where it is always 0)
    ## the emulator's cutoff: posterior S_gw is 0 (the slab) or above S_cut
    s_cut = post.cutoff_frac*post.floor
    spectrum = dict(fi.spectrum_summary(flat_S, data.truth_S, s_cut), cutoff_frac=post.cutoff_frac,
                    max_r_hat=float(np.nanmax(summ['S']['r_hat'])), min_n_eff=float(np.nanmin(summ['S']['n_eff'])))
    ## the chosen n_quad's error on 64 posterior draws, against 512 nodes
    pick = np.random.default_rng(args.seed).choice(C*D, size=min(64, C*D), replace=False)
    with timed(logger, f"n_quad {args.n_quad} error on {pick.size} posterior draws, against 512 nodes"):
        quad = fi.quadrature_errors(post, flat_th[pick], flat_y[pick], n_quads=(args.n_quad,), ref=512, n_grad=2,
                                    progress=True)
    ex = res.extra
    summary = dict(parameters=params, spectrum=spectrum, divergences=int(ex['diverging'].sum()),
                   tree_depth_mean=float(np.log2(ex['num_steps'] + 1).mean()),
                   num_steps_max=int(ex['num_steps'].max()), step_size=np.unique(ex['adapt_state.step_size']).tolist(),
                   accept_prob_mean=float(ex['accept_prob'].mean()), seconds=res.meta['seconds'],
                   gradients_sampling=res.meta['gradients_sampling'], quadrature_on_posterior=quad[args.n_quad],
                   settings=res.meta['settings'])
    with open(os.path.join(args.outdir, 'summary.json'), 'w') as fh_:
        json.dump(summary, fh_, indent=1)

    with timed(logger, "corner, trace and spectrum plots"):
        plot_corner(os.path.join(args.outdir, 'corner.png'), flat_th, truth, names)
        plot_trace(os.path.join(args.outdir, 'trace.png'), res.theta, ln_post, truth, names)
        plot_spectrum(os.path.join(args.outdir, 'spectrum.png'), data.fs, flat_S, data.truth_S, data.data_psd,
                      data.noise_psd, s_cut)
        plot_spectrum_x(os.path.join(args.outdir, 'spectrum_x.png'), data.fs, flat_y, np.asarray(post.truth[1])[0],
                        post.floor, post.cutoff_frac)
    with timed(logger, "log-likelihood, spectral-draw, N_res and astrophysical-distribution plots"):
        ## ln L = ln_post less the analytic hyperprior (flow + data + resolved terms; no further flow evaluation)
        ln_like = ln_post - np.asarray(fi.log_hyperprior(flat_th)).reshape(C, D)
        plot_loglike(os.path.join(args.outdir, 'loglike.png'), ln_like, 'ln L (flow + data + resolved)')
        plot_spectral_draws(os.path.join(args.outdir, 'spectral_draws.png'), data.fs, flat_S, ln_like.ravel(),
                            data.data_psd, data.noise_psd, data.sigma, seed=args.seed)
        ## posterior predictive N_res: one emulator draw of the per-band counts at each of up to 2000 contexts
        pick = np.random.default_rng(args.seed).choice(C*D, size=min(2000, C*D), replace=False)
        N_bands, _ = em.sample(flat_th[pick])
        plot_nres_predictive(os.path.join(args.outdir, 'Nres_hist.png'), N_bands.sum(axis=1), int(data.nres_f.sum()))
        plot_astro_posterior(os.path.join(args.outdir, 'astro_distributions.png'), flat_th, data.theta_res,
                             post.consts.bounds, seed=args.seed)
        ## the dataset's own plot (as make_flow_toy_data writes it); older files lack the seed and N_tot it shows
        if 'seed' in data.meta and 'N_tot' in data.meta:
            plot_toy_spec(os.path.join(args.outdir, 'data_spectrum.png'), data)
        else:
            logger.warning("the dataset's meta has no seed or N_tot; skipping data_spectrum.png")
    for n, p in params.items():
        print("{:>18}: truth {:.4g}, mean {:.4g} +- {:.3g}, 90% [{:.4g}, {:.4g}] {}, R-hat {:.3f}, ESS {:.0f}".format(
            n, p['truth'], p['mean'], p['std'], p['q05'], p['q95'], 'ok' if p['truth_in_90'] else 'MISS', p['r_hat'],
            p['n_eff']))
    zero = 'S_gw <= S_cut' if post.cutoff_frac > 0 else 'S_gw = 0'
    print("spectrum: max R-hat {:.3f}, min ESS {:.0f}, truth inside 90% in {:.0%} of bins; {} bins with true {z}, "
          "mean P({z}) there {:.2f}; max P({z}) elsewhere {:.2f}".format(
              spectrum['max_r_hat'], spectrum['min_n_eff'], spectrum['truth_in_90_fraction'], spectrum['zero_truth_bins'],
              spectrum['p_zero_at_zero_truth'], spectrum['p_zero_max_at_nonzero_truth'], z=zero))
    print("divergences {}, mean tree depth {:.1f}, accept {:.2f}, run {:.0f} s; n_quad {} error on posterior draws: "
          "{:.1e} nats".format(summary['divergences'], summary['tree_depth_mean'], summary['accept_prob_mean'],
                               res.meta['seconds']['run'], args.n_quad, quad[args.n_quad]['value']), flush=True)
    print("wrote", args.outdir)


def cli(argv=None):
    '''

    Parse the command line and run main.

    Arguments
    ------------------------------
    argv : list of str or None
    	Arguments; None reads sys.argv. (Default: None)

    Returns
    ------------------------------
    None

    '''
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('emulator', type=str)
    parser.add_argument('data', type=str)
    parser.add_argument('outdir', type=str)
    parser.add_argument('--n_quad', type=int, default=8,
                        help="Gauss-Legendre nodes of the flow's count dequantization. Default 8 (within 2e-4 nats of "
                             "512 nodes near the truth for the production flow; check_flow_inference.py section 7).")
    parser.add_argument('--width', type=float, default=0.1, help="Logistic width (SNR) of the resolved-GB term.")
    parser.add_argument('--chains', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=500)
    parser.add_argument('--samples', type=int, default=500)
    parser.add_argument('--init', choices=['map', 'prior', 'truth'], default='map')
    parser.add_argument('--diag', action='store_true', help="Diagonal mass matrix (default dense).")
    parser.add_argument('--target_accept', type=float, default=0.8)
    parser.add_argument('--max_tree_depth', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--time_only', type=int, default=0,
                        help="Time this many warmup iterations and project the full run's cost, then stop.")
    add_verbosity_args(parser)
    main(parser.parse_args(argv))


if __name__ == '__main__':
    cli()
