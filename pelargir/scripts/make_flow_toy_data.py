"""
Simulates the flow toy-model dataset (flow_inference.ToyData): one galaxy from the JAX forward model at
the truth, its unperturbed total PSD as the data (as run_pelargir), and its resolved binaries as the
fixed resolved-GB state. The default truth is Table 1's Lambda, rho_thresh = 7,
lambda_tot = 1e7, a natural-log data width of 0.1, on the flow's default grid. The galaxy is thresholded on
n_bins_thresh nominal bins (a multiple of n_bins; default n_bins) and heterodyned onto the n_bins model bins,
matching the training set the emulator was trained on. A spectral plot of the dataset (true S_gw, data and LISA
noise, labelled with N_res and N_tot) is written beside it as <stem>_spec.png.

Usage
-----
    python -m pelargir.scripts.make_flow_toy_data out.npz [--seed 150914] [--rho 7] [--lambda_tot 1e7]
                                                  [--sigma 0.1] [--fmin 1e-4] [--fmax 1e-3] [--n_bins 45]
                                                  [--n_bins_thresh N]
"""
import os
import logging
import argparse

from pelargir.log_utils import add_verbosity_args, setup_logging, timed

logger = logging.getLogger('pelargir.scripts.make_flow_toy_data')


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


def main(args):
    '''

    Simulate the dataset and save it.

    Arguments
    ------------------------------
    args : argparse.Namespace
    	Parsed arguments (see cli).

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

    fbins = fd.count_fbins(args.fmin, args.fmax, args.n_bins)
    n_bins_thresh = fd.n_bins_thresh_of(fbins, args.n_bins_thresh)
    with timed(logger, f"simulating one galaxy at the fiducial hyperparameters (rho {args.rho:g}, lambda_tot "
                       f"{args.lambda_tot:.3g}, {fbins.size - 1} modelled bins from {n_bins_thresh} nominal bins)"):
        data = fi.simulate_toy_data(fi.FIDUCIAL, args.rho, args.lambda_tot, fbins, args.seed, args.sigma,
                                    n_bins_thresh=n_bins_thresh)
    data.save(args.outfile)
    plot_path = os.path.splitext(args.outfile)[0] + '_spec.png'
    plot_toy_spec(plot_path, data)
    print("saved {}: N_tot = {}, {} resolved binaries in {} modelled bins; plot {}".format(
        args.outfile, data.meta['N_tot'], data.theta_res.shape[0], data.fs.size, plot_path))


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
    parser.add_argument('outfile', type=str)
    parser.add_argument('--seed', type=int, default=150914)
    parser.add_argument('--rho', type=float, default=7.0, help="True rho_thresh.")
    parser.add_argument('--lambda_tot', type=float, default=1e7, help="True rate of N_tot ~ Poisson.")
    parser.add_argument('--sigma', type=float, default=0.1, help="Natural-log width of the data likelihood.")
    parser.add_argument('--fmin', type=float, default=1e-4)
    parser.add_argument('--fmax', type=float, default=1e-3)
    parser.add_argument('--n_bins', type=int, default=45,
                        help="Model (heterodyned) bins on [fmin, fmax]. Default 45 (2e-5 Hz bins up to 1 mHz).")
    parser.add_argument('--n_bins_thresh', type=int, default=None,
                        help="Nominal bins the thresholding runs on, a multiple of n_bins. Default: n_bins.")
    add_verbosity_args(parser)
    main(parser.parse_args(argv))


if __name__ == '__main__':
    cli()
