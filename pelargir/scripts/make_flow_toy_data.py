"""
Simulates the flow toy-model dataset (flow_inference.ToyData): one galaxy from the JAX forward model at
the truth, its unperturbed total PSD as the data (as run_pelargir), and its resolved binaries as the
fixed resolved-GB state. The default truth is Table 1's Lambda, rho_thresh = 7 and lambda_tot = 1e6
(arXiv:2604.03390 Sec. IV, whose toy model simulates N = 10^6 binaries), with a natural-log data width of 0.1,
on the flow's default grid. The truth can be set as one vector (--params, in the plots' order:
flows.data.CONTEXT_NAMES, but lambda_tot itself rather than its log10) or one parameter at a time (--m_mu, ...,
--lambda_tot; the rest keep their defaults), not both. The galaxy is thresholded on
n_bins_thresh nominal bins (a multiple of n_bins; default n_bins) and heterodyned onto the n_bins model bins,
matching the training set the emulator was trained on. A spectral plot of the dataset (true S_gw, data and LISA
noise, labelled with N_res and N_tot) is written beside it as <stem>_spec.png.

Usage
-----
    python -m pelargir.scripts.make_flow_toy_data out.npz [--seed 150914]
                                                  [--params m_mu,m_sigma,rh_disk,r_bulge,q_bd,a_alpha,rho,lambda_tot]
                                                  [--m_mu 0.6] [--m_sigma 0.15] [--rh_disk 3.31] [--r_bulge 0.75]
                                                  [--q_bd 0.33] [--a_alpha 0.5] [--rho 7] [--lambda_tot 1e6]
                                                  [--sigma 0.1] [--fmin 1e-4] [--fmax 1e-3] [--n_bins 45]
                                                  [--n_bins_thresh N]
"""
import os
import logging
import argparse

from pelargir.log_utils import add_verbosity_args, setup_logging, timed

logger = logging.getLogger('pelargir.scripts.make_flow_toy_data')

## the single-parameter options, in --params order (flows.data.CONTEXT_NAMES, with lambda_tot for log10_lambda_tot)
PARAM_NAMES = ('m_mu', 'm_sigma', 'rh_disk', 'r_bulge', 'q_bd', 'a_alpha', 'rho', 'lambda_tot')
## defaults: Table 1's Lambda (flow_inference.FIDUCIAL), rho_thresh = 7 and lambda_tot = 1e6 (Sec. IV of
## arXiv:2604.03390)
DEFAULTS = (0.6, 0.15, 3.31, 0.75, 0.33, 0.5, 7.0, 1e6)


def plot_toy_spec(path, data, clip_val=None):
    '''

    Spectral plot of a toy dataset on its band: the true max(S_gw, clip_val) in the training plots' colour, the
    observed data PSD (S_gw + S_n) in grey, the smooth LISA noise, and the floor line if any bin is on it;
    labelled with the resolved count N_res across the modelled bins and the drawn N_tot.

    Arguments
    ------------------------------
    path : str
    	Output file.
    data : flow_inference.ToyData
    	The dataset.
    clip_val : float or None
    	Floor of the plotted S_gw [1/Hz]; None uses make_training_set_plots.CLIP_VAL. (Default: None)

    Returns
    ------------------------------
    None

    '''
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pelargir.utils import set_style
    from pelargir.scripts import make_training_set_plots as tsp
    clip_val = tsp.CLIP_VAL if clip_val is None else clip_val
    set_style()
    fs = data.fs
    ## the floor line (and the axis down to it) only when some bin is on it; otherwise matplotlib's y-range
    clipped = np.any(data.truth_S <= clip_val)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    tsp._noise_and_floor(ax, clip_val, fs[0], fs[-1], floor=clipped)
    ax.plot(fs, data.data_psd, color='0.5', lw=0.8, label=r'data ($S_{\rm GW} + S_n$)', zorder=2)
    ax.plot(fs, np.maximum(data.truth_S, clip_val), color=tsp.COLOR, label=r'true $S_{\rm GW}$', zorder=3)
    ax.set_xlim(fs[0], fs[-1])
    if clipped:
        ax.set_ylim(bottom=0.5*clip_val)
    ax.set_xlabel('f [Hz]')
    ax.set_ylabel('PSD [1/Hz]')
    ax.set_title('Toy data (seed {}): {}'.format(data.meta['seed'], tsp.context_label(data.truth_theta)), fontsize=7)
    ## lower left: the falling spectra fill the upper left
    ax.text(0.03, 0.05, '$N_{{\\rm res}} = {:d}$\n$N_{{\\rm tot}} = {:d}$'.format(int(np.sum(data.nres_f)),
                                                                               int(data.meta['N_tot'])),
            transform=ax.transAxes, ha='left', va='bottom', fontsize=11)
    ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def truth_from_args(args):
    '''

    The true parameters from the parsed arguments: all eight from --params, or each single-parameter option that
    was given over DEFAULTS.

    Arguments
    ------------------------------
    args : argparse.Namespace
    	Parsed arguments (see cli): params (str or None) and one attribute per PARAM_NAMES entry (float or None).

    Returns
    ------------------------------
    theta6 : tuple of float
    	True Lambda, GalacticBinaryPrior.pop_params order.
    rho : float
    	True SNR threshold.
    lambda_tot : float
    	True rate of N_tot ~ Poisson.

    '''
    singles = {n: getattr(args, n) for n in PARAM_NAMES if getattr(args, n) is not None}
    if args.params is not None:
        if singles:
            raise ValueError("--params sets every parameter; drop --{} or give it in --params".format(
                ', --'.join(singles)))
        values = tuple(float(v) for v in args.params.split(','))
        if len(values) != len(PARAM_NAMES):
            raise ValueError("--params needs {} values ({}), got {}".format(len(PARAM_NAMES), ','.join(PARAM_NAMES),
                                                                           len(values)))
    else:
        values = tuple(singles.get(n, d) for n, d in zip(PARAM_NAMES, DEFAULTS))
    return values[:6], values[6], values[7]


def main(args):
    '''

    Simulate the dataset and save it.

    Arguments
    ------------------------------
    args : argparse.Namespace
    	Parsed arguments (see parse_args), with the truth as args.truth.

    Returns
    ------------------------------
    None

    '''
    os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR', 'platform')
    setup_logging(args.verbose, args.quiet)
    from pelargir import backend
    backend.set_backend('jax')
    from pelargir.flows import data as fd
    from pelargir.inference import flow_inference as fi
    import numpy as np
    from pelargir.scripts import make_training_set_plots as tsp

    theta6, rho, lambda_tot = args.truth
    truth = np.array(list(theta6) + [rho, np.log10(lambda_tot)])
    ## a truth outside the flow's hyperprior has zero posterior density, so no sampler can recover it
    if not np.isfinite(float(fi.log_hyperprior(truth[None, :])[0])):
        logger.warning("the truth is outside the flow hyperprior's support (flows.data.HYPERPRIOR); its posterior "
                       "density is 0 there")
    fbins = fd.count_fbins(args.fmin, args.fmax, args.n_bins)
    n_bins_thresh = fd.n_bins_thresh_of(fbins, args.n_bins_thresh)
    with timed(logger, "simulating one galaxy at {} ({} modelled bins from {} nominal bins)".format(
            tsp.context_label(truth), fbins.size - 1, n_bins_thresh)):
        data = fi.simulate_toy_data(theta6, rho, lambda_tot, fbins, args.seed, args.sigma,
                                    n_bins_thresh=n_bins_thresh)
    data.save(args.outfile)
    plot_path = os.path.splitext(args.outfile)[0] + '_spec.png'
    plot_toy_spec(plot_path, data)
    print("saved {}: N_tot = {}, {} resolved binaries in {} modelled bins; plot {}".format(
        args.outfile, data.meta['N_tot'], data.theta_res.shape[0], data.fs.size, plot_path))


def parse_args(argv=None):
    '''

    Parse the command line, with the true parameters (truth_from_args) attached as args.truth.

    Arguments
    ------------------------------
    argv : list of str or None
    	Arguments; None reads sys.argv. (Default: None)

    Returns
    ------------------------------
    args : argparse.Namespace
    	Parsed arguments; args.truth is (theta6, rho, lambda_tot).

    '''
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('outfile', type=str)
    parser.add_argument('--seed', type=int, default=150914)
    parser.add_argument('--params', type=str, default=None,
                        help="All eight true parameters, comma-separated: {} (lambda_tot itself, not its log10). "
                             "Not with the single-parameter options.".format(','.join(PARAM_NAMES)))
    helps = dict(rho="True rho_thresh.", lambda_tot="True rate of N_tot ~ Poisson.")
    for n, d in zip(PARAM_NAMES, DEFAULTS):
        parser.add_argument('--' + n, type=float, default=None,
                            help="{} Default {:g}.".format(helps.get(n, "True " + n + "."), d))
    parser.add_argument('--sigma', type=float, default=0.1, help="Natural-log width of the data likelihood.")
    parser.add_argument('--fmin', type=float, default=1e-4)
    parser.add_argument('--fmax', type=float, default=1e-3)
    parser.add_argument('--n_bins', type=int, default=45,
                        help="Model (heterodyned) bins on [fmin, fmax]. Default 45 (2e-5 Hz bins up to 1 mHz).")
    parser.add_argument('--n_bins_thresh', type=int, default=None,
                        help="Nominal bins the thresholding runs on, a multiple of n_bins. Default: n_bins.")
    add_verbosity_args(parser)
    args = parser.parse_args(argv)
    try:
        args.truth = truth_from_args(args)
    except ValueError as err:
        parser.error(str(err))
    return args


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
    main(parse_args(argv))


if __name__ == '__main__':
    cli()
