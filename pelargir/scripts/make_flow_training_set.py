"""
Generates a flows.data.TrainingSet from the JAX forward model: n_draws hyperprior draws (flows.data.HYPERPRIOR,
including rho_thresh and lambda_tot) x n_real realizations each, with per-bin N_res and S_gw on n_bins model
bins on [fmin, fmax] (default 495 bins up to 10 mHz, where the noise reaches its floor: 99 bands of 5; bins with
S_gw = 0 are kept, the flows model log10(S_gw + C)). Each galaxy is thresholded on n_bins_thresh nominal bins
(a multiple of n_bins; default n_bins) and heterodyned on the GPU onto the model bins: N_res summed and S_gw
averaged over each model bin's nominal bins. Runs on the jax backend; batches are sized to the GPU's free memory unless
--max_binaries_per_batch is given. Set JAX_COMPILATION_CACHE_DIR to reuse compiled kernels across runs.
Once the set is saved, make_training_set_plots writes its diagnostic plots to <stem>_plots/ (or --plot_dir)
unless --no_plots is given.

Usage (with pelargir installed; or run this file with python)
-----
    pelargir-make-flow-set out.npz [--n_draws 3200] [--n_real 5] [--fmin 1e-4] [--fmax 1e-2]
                                     [--n_bins 495] [--n_bins_thresh N] [--seed 1] [--max_binaries_per_batch N]
                                     [--chunk_dir chunks/] [--no_plots] [--plot_dir train_plots/]
                                     [--n_devices N]
"""
import os
import logging
import argparse

from pelargir.log_utils import add_verbosity_args, setup_logging, timed

logger = logging.getLogger('pelargir.scripts.make_flow_training_set')


def main(args):
    ## JAX's default allocator fragments across the many batch shapes and runs out of memory on 8 GB
    os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR', 'platform')
    ## INFO messages say whether the run is new or resuming; the forward model shows a bar per tier
    setup_logging(args.verbose, args.quiet)
    from pelargir import backend
    backend.set_backend('jax')
    from pelargir.flows import data as flow_data

    fbins = flow_data.count_fbins(args.fmin, args.fmax, args.n_bins)
    n_bins_thresh = flow_data.n_bins_thresh_of(fbins, args.n_bins_thresh)
    logger.info("%d modelled bins on [%.3g, %.3g] Hz, thresholded on %d nominal bins (%d per model bin); "
                "%d draws x %d realizations", fbins.size - 1, args.fmin, args.fmax, n_bins_thresh,
                n_bins_thresh//(fbins.size - 1), args.n_draws, args.n_real)
    ts = flow_data.draw_training_set(args.n_draws, args.n_real, fbins, args.seed, prefilter_snr=args.prefilter_snr,
                                     n_bins_thresh=n_bins_thresh,
                                     max_binaries_per_batch=args.max_binaries_per_batch, chunk_dir=args.chunk_dir,
                                     devices=args.n_devices, progress=not args.quiet)
    ## written atomically: a job killed mid-save must not leave a file the next stage would trust
    with timed(logger, f"saving {args.outfile}"):
        tmp = args.outfile + '.tmp.npz'
        ts.save(tmp)
        os.replace(tmp, args.outfile)
    n_sim = ts.meta['simulated_galaxies']
    print("saved {} rows to {} ({:.0f} s; {} galaxies simulated this run, {} done in earlier runs, {:.1f} ms each; "
          "{} compiles, {} overflow reruns)".format(ts.context.shape[0], args.outfile, ts.meta['seconds'], n_sim,
                                                    ts.meta['resumed_galaxies'], 1e3*ts.meta['seconds']/max(n_sim, 1),
                                                    ts.meta['compiles'], ts.meta['overflow_reruns']))
    if args.no_plots:
        return
    from pelargir.scripts import make_training_set_plots as plots
    plot_dir = plots.default_plot_dir(args.outfile) if args.plot_dir is None else args.plot_dir
    ## the set is already saved, so a plotting failure is reported without failing the run
    try:
        with timed(logger, f"plotting the training set to {plot_dir}"):
            plots.make_plots(ts, plot_dir)
    except Exception:
        logger.exception("plotting the training set failed; rerun make_training_set_plots on %s", args.outfile)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('outfile', type=str)
    parser.add_argument('--n_draws', type=int, default=3200)
    parser.add_argument('--n_real', type=int, default=5)
    parser.add_argument('--fmin', type=float, default=1e-4)
    parser.add_argument('--fmax', type=float, default=1e-2, help="Top of the modelled band [Hz]. Default 10 mHz.")
    parser.add_argument('--n_bins', type=int, default=495,
                        help="Model (heterodyned) bins on [fmin, fmax]. Default 495 (2e-5 Hz bins up to 10 mHz).")
    parser.add_argument('--n_bins_thresh', type=int, default=None,
                        help="Nominal bins the thresholding runs on, a multiple of n_bins. Default: n_bins (no "
                             "heterodyning).")
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--prefilter_snr', type=float, default=1.0)
    parser.add_argument('--chunk_dir', type=str, default=None,
                        help="Save the plan and each batch here as it completes and reuse them (resumable runs).")
    parser.add_argument('--max_binaries_per_batch', type=float, default=None,
                        help="Drawn binaries (galaxies x chunks x DRAW_CHUNK) per jitted batch. Default: fill 80%% of "
                             "the GPU's free memory (galaxies are drawn in chunks, so memory doesn't grow with N).")
    parser.add_argument('--n_devices', type=int, default=None,
                        help="GPUs to spread batches over (one worker thread each). Default: every visible GPU.")
    parser.add_argument('--no_plots', action='store_true', help="Skip the diagnostic plots (make_training_set_plots).")
    parser.add_argument('--plot_dir', type=str, default=None,
                        help="Directory of the diagnostic plots. Default: <stem>_plots/ beside outfile.")
    add_verbosity_args(parser)
    main(parser.parse_args(argv))


if __name__ == '__main__':
    cli()
