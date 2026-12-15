"""
The end-of-run plots of a flow toy-model run (run_flow_eryn, with or without --gibbs, or run_flow_hmc), written by
those scripts through make_run_plots and regenerated from a finished run's outdir by this script's command line,
without re-running the sampler.

Writes to outdir:
- corner.png, trace.png (per-chain parameters and ln_post), spectrum.png (S_gw: quantiles, P(S_gw = 0) per bin,
  residual in noise units), spectrum_x.png (x - x_true, x = log10(S_gw + C))
- loglike.png (ln L per chain or walker: Eryn's stored T = 1 log likelihood, data + resolved terms under flow_prior
  tempering and flow + data + resolved under 'all'; for NUTS ln_post less the hyperprior, flow + data + resolved),
  spectral_draws.png (posterior S_gw + S_n draws over the data, coloured by ln L), Nres_hist.png (posterior predictive
  total N_res, one emulator draw at each of up to 2000 posterior contexts, against the observed count),
  astro_distributions.png (posterior conditional m_1, m_2, d_L, a over the full population and the resolved binaries;
  the full population is the dataset's own galaxy, rebuilt from its seed, or a new realization of the true population
  when it can't be) and data_spectrum.png (the dataset, as make_flow_toy_data plots it)

The emulator and dataset paths come from the run's summary.json (recorded since run_flow_eryn and run_flow_hmc
started writing them); --emulator and --data override them, and are needed for older runs. The posterior's n_quad
and width, and the default seed, are the run's own (samples.npz meta). summary.json and compare.png are not rewritten.

Usage
-----
    python -m pelargir.scripts.plot_flow_run outdir [--emulator emulator_dir] [--data data.npz] [--seed N]
"""
import os
import json
import logging
import argparse

from pelargir.log_utils import add_verbosity_args, setup_logging, timed

logger = logging.getLogger('pelargir.scripts.plot_flow_run')


def make_run_plots(outdir, res, data, post, seed=0):
    '''

    Write every end-of-run plot of a flow run to outdir (see the module docstring). The jax backend must already be
    set.

    Arguments
    ------------------------------
    outdir : str
    	Output directory.
    res : flow_eryn.ErynResult or flow_hmc.HMCResult
    	The run's samples.
    data : flow_inference.ToyData
    	The run's dataset.
    post : flow_inference.FlowPosterior
    	The run's posterior (emulator, dataset, n_quad and width).
    seed : int
    	Seed of the plotted draws' picks and of a new full-population realization. (Default: 0)

    Returns
    ------------------------------
    None

    '''
    import numpy as np
    from pelargir.flows import data as fd
    from pelargir.inference import flow_inference as fi
    from pelargir import plotting as fp
    from pelargir.log_utils import progress_bar
    from pelargir.scripts.make_flow_toy_data import plot_toy_spec

    if hasattr(res, 'log_like'):
        ## Eryn: (steps, walkers) -> (walkers, steps), one row per walker, as an HMC chain
        theta, y, S = (np.swapaxes(a, 0, 1) for a in (res.theta, res.y, res.S))
        ## T = 1 stored likelihood per walker: under flow_prior tempering the flow term is in the prior
        ln_like = res.log_like[:, 0].T
        ln_post = ln_like + res.log_prior[:, 0].T
        terms = 'data + resolved' if res.meta['settings']['tempering'] == 'flow_prior' else 'flow + data + resolved'
    else:
        theta, y, S = res.theta, res.y, res.S
    C, D, _ = theta.shape
    flat_th, flat_y, flat_S = theta.reshape(C*D, 8), y.reshape(C*D, -1), S.reshape(C*D, -1)
    if not hasattr(res, 'log_like'):
        ln_post = np.concatenate([np.asarray(post.ln_post(flat_th[i:i+256], flat_y[i:i+256]))
                                  for i in progress_bar(range(0, C*D, 256), desc='ln_post of the draws', unit='batch',
                                                        leave=False)]).reshape(C, D)
        ## ln L = ln_post less the analytic hyperprior (flow + data + resolved terms; no further flow evaluation)
        ln_like = ln_post - np.asarray(fi.log_hyperprior(flat_th)).reshape(C, D)
        terms = 'flow + data + resolved'
    names, truth = fd.CONTEXT_NAMES, data.truth_theta
    ## the emulator's cutoff: posterior S_gw is 0 (the slab) or above S_cut
    s_cut = post.cutoff_frac*post.floor

    with timed(logger, "corner, trace and spectrum plots"):
        fp.plot_corner(os.path.join(outdir, 'corner.png'), flat_th, truth, names)
        fp.plot_trace(os.path.join(outdir, 'trace.png'), theta, ln_post, truth, names)
        fp.plot_spectrum(os.path.join(outdir, 'spectrum.png'), data.fs, flat_S, data.truth_S, data.data_psd,
                         data.noise_psd, s_cut)
        fp.plot_spectrum_x(os.path.join(outdir, 'spectrum_x.png'), data.fs, flat_y, np.asarray(post.truth[1])[0],
                           post.floor, post.cutoff_frac)
    with timed(logger, "log-likelihood, spectral-draw, N_res and astrophysical-distribution plots"):
        fp.plot_loglike(os.path.join(outdir, 'loglike.png'), ln_like, 'ln L ({})'.format(terms))
        fp.plot_spectral_draws(os.path.join(outdir, 'spectral_draws.png'), data.fs, flat_S, ln_like.ravel(),
                               data.data_psd, data.noise_psd, data.sigma, seed=seed)
        ## posterior predictive N_res: one emulator draw of the per-band counts at each of up to 2000 contexts
        pick = np.random.default_rng(seed).choice(C*D, size=min(2000, C*D), replace=False)
        N_bands, _ = post.emulator.sample(flat_th[pick])
        fp.plot_nres_predictive(os.path.join(outdir, 'Nres_hist.png'), N_bands.sum(axis=1), int(data.nres_f.sum()))
        theta_all, exact = fi.toy_population(data, post.consts.bounds, seed=seed)
        fp.plot_astro_posterior(os.path.join(outdir, 'astro_distributions.png'), flat_th, data.theta_res,
                                post.consts.bounds, theta_all=theta_all,
                                all_label='All' if exact else 'All (new realization)', seed=seed)
        ## the dataset's own plot (as make_flow_toy_data writes it); older files lack the seed and N_tot it shows
        if 'seed' in data.meta and 'N_tot' in data.meta:
            plot_toy_spec(os.path.join(outdir, 'data_spectrum.png'), data)
        else:
            logger.warning("the dataset's meta has no seed or N_tot; skipping data_spectrum.png")


def main(args):
    '''

    Load a finished flow run and regenerate its plots.

    Arguments
    ------------------------------
    args : argparse.Namespace
    	Parsed arguments (see cli).

    Returns
    ------------------------------
    None

    '''
    setup_logging(args.verbose, args.quiet)
    samples = os.path.join(args.outdir, 'samples.npz')
    summary = os.path.join(args.outdir, 'summary.json')
    paths = {}
    if os.path.exists(summary):
        with open(summary) as fh_:
            paths = json.load(fh_).get('paths', {})
    emulator = args.emulator or paths.get('emulator')
    data_path = args.data or paths.get('data')
    if emulator is None or data_path is None:
        raise SystemExit("{} records no emulator or data path (runs before the paths were recorded); pass "
                         "--emulator and --data".format(summary))

    from pelargir import backend
    backend.set_backend('jax')
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from pelargir.flows import data as fd
    from pelargir.inference import flow_inference as fi
    from pelargir.utils import set_style
    set_style()

    ## Eryn results store the log likelihood and prior; NUTS ones the sampler's extra fields
    if 'log_like' in np.load(samples).files:
        from pelargir.inference.flow_eryn import ErynResult as Result
    else:
        from pelargir.inference.flow_hmc import HMCResult as Result
    res = Result.load(samples)
    settings = res.meta['settings']
    with timed(logger, f"loading the emulator from {emulator}"):
        em = fd.load_emulator(emulator)
    data = fi.ToyData.load(data_path)
    if res.y.shape[-1] != data.fs.size:
        raise SystemExit("{} has {} bins but the run's y has {}: not this run's dataset".format(
            data_path, data.fs.size, res.y.shape[-1]))
    post = fi.FlowPosterior(em, data, width=settings['width'], n_quad=settings['n_quad'])
    ## the run recorded its emulator's floor and cutoff; a mismatch means a different emulator
    if not np.isclose(post.floor, settings['floor']) or not np.isclose(post.cutoff_frac, settings['cutoff_frac']):
        logger.warning("emulator floor %g and cutoff_frac %g differ from the run's (%g, %g): %s may not be the run's "
                       "emulator", post.floor, post.cutoff_frac, settings['floor'], settings['cutoff_frac'], emulator)
    seed = settings['seed'] if args.seed is None else args.seed
    make_run_plots(args.outdir, res, data, post, seed=seed)
    print("wrote the plots of", args.outdir, flush=True)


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
    parser.add_argument('outdir', type=str, help="The run's output directory (holding samples.npz).")
    parser.add_argument('--emulator', type=str, default=None,
                        help="Emulator directory. Default: the path in the run's summary.json.")
    parser.add_argument('--data', type=str, default=None,
                        help="Dataset (.npz). Default: the path in the run's summary.json.")
    parser.add_argument('--seed', type=int, default=None, help="Seed of the plotted draws. Default: the run's seed.")
    add_verbosity_args(parser)
    main(parser.parse_args(argv))


if __name__ == '__main__':
    cli()
