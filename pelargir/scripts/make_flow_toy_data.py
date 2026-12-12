"""
Simulates the flow toy-model dataset (flow_inference.ToyData): one galaxy from the JAX forward model at
the truth, its unperturbed total PSD as the data (as run_pelargir), and its resolved binaries as the
fixed resolved-GB state. The default truth is Table 1's Lambda, rho_thresh = 7,
lambda_tot = 1e7, a natural-log data width of 0.1, on the flow's default grid. The galaxy is thresholded on
n_bins_thresh nominal bins (a multiple of n_bins; default n_bins) and heterodyned onto the n_bins model bins,
matching the training set the emulator was trained on.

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
    print("saved {}: N_tot = {}, {} resolved binaries in {} modelled bins".format(
        args.outfile, data.meta['N_tot'], data.theta_res.shape[0], data.fs.size))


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
