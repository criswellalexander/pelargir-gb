"""
Diagnostic plots of a flow training set (flows.data.TrainingSet), run by pelargir-make-flow-set once the
set is saved, or on its own on any saved set:

  spec_range.png   median and central 95% of S_gw over every row (all draws and realizations pooled), over
                   the LISA noise, with the fraction of rows on the floor per bin below
  spec_draws.png   2 x 5 panels, each every realization of one seeded-random hyperprior draw

S_gw is plotted as max(S_gw, clip_val): values at or below clip_val (exact zeros included) sit on a dotted
floor line, so zero-foreground bins stay visible on the log axis. Both figures span 0.1-10 mHz.

Usage
-----
    python -m pelargir.scripts.make_training_set_plots train.npz [--plot_dir train_plots/] [--clip_val 1e-43]
                                                                 [--seed 0]
"""
import os
import logging
import argparse

import numpy as np

from pelargir.log_utils import add_verbosity_args, setup_logging, timed

logger = logging.getLogger('pelargir.scripts.make_training_set_plots')

COLOR = 'mediumorchid'
FMIN, FMAX = 1e-4, 1e-2
N_PANELS = 10
CLIP_VAL = 1e-43
## compact TeX names of flows.data.CONTEXT_NAMES, in order
CONTEXT_TEX = [r'\mu_m', r'\sigma_m', r'r_d', r'r_b', r'q', r'\alpha', r'\rho', r'\lambda']


def default_plot_dir(path):
    '''

    The default plot directory of a training set file: <stem>_plots/ beside it.

    Arguments
    ------------------------------
    path : str
    	Training set file, e.g. train.npz.

    Returns
    ------------------------------
    plot_dir : str
    	e.g. train_plots/ in the same directory.

    '''
    return os.path.splitext(str(path))[0] + '_plots'


def _noise_and_floor(ax, clip_val):
    '''Draw the smooth LISA noise (dashed black, lowest z-order) and the dotted floor line on ax.'''
    from pelargir.utils import lisa_noise_psd
    f = np.geomspace(FMIN, FMAX, 2000)
    ax.loglog(f, lisa_noise_psd(f, cpu=True), ls='--', color='k', lw=1.0, label='LISA noise', zorder=0)
    ax.axhline(clip_val, color='0.3', ls=':', lw=1, label=r'floor ($S_{\rm GW} \leq$ ' + '{:.0e})'.format(clip_val),
               zorder=1)


def plot_spec_range(path, fs, S, clip_val=CLIP_VAL):
    '''

    spec_range.png: the median and central 95% interval of max(S_gw, clip_val) over every row, over the LISA
    noise; below, the fraction of rows on the floor (S_gw <= clip_val) per bin.

    Arguments
    ------------------------------
    path : str
    	Output file.
    fs : numpy.ndarray
    	(Nf',) model bin frequencies [Hz].
    S : numpy.ndarray
    	(R, Nf') S_gw per row [1/Hz].
    clip_val : float
    	Floor of the plotted S_gw [1/Hz]. (Default: CLIP_VAL)

    Returns
    ------------------------------
    None

    '''
    import matplotlib.pyplot as plt
    q = np.percentile(np.maximum(S, clip_val), [2.5, 50, 97.5], axis=0)
    fig, (ax, ax1) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    _noise_and_floor(ax, clip_val)
    ax.fill_between(fs, q[0], q[2], color=COLOR, alpha=0.6, lw=0, label='95% interval', zorder=2)
    ax.plot(fs, q[1], color=COLOR, label='median', zorder=3)
    ax.set_xlim(FMIN, FMAX)
    ## room below the floor line so the clipped values stay visible
    ax.set_ylim(bottom=0.5*clip_val)
    ax.set_ylabel(r'$S_{\rm GW}$ [1/Hz]')
    ax.set_title('{} training spectra'.format(S.shape[0]), fontsize=12)
    ax.legend(fontsize=9)
    ax1.step(fs, np.mean(S <= clip_val, axis=0), where='mid', color=COLOR)
    ax1.set_xscale('log')
    ax1.set_xlabel('f [Hz]')
    ax1.set_ylabel(r'$P(S_{\rm GW} \leq$ clip$)$')
    ax1.set_ylim(-0.05, 1.05)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def context_title(draw, context):
    '''

    One-line compact TeX title of a hyperprior draw: its index and all 8 context values.

    Arguments
    ------------------------------
    draw : int
    	Draw index.
    context : numpy.ndarray
    	(8,) context, flows.data.CONTEXT_NAMES order (the last is log10 lambda_tot).

    Returns
    ------------------------------
    title : str
    	e.g. "#12: $\\mu_m$=0.62, ..., $\\lambda$=1.2e+07".

    '''
    values = list(context[:-1]) + [10**context[-1]]
    fmt = ['{:.2f}']*7 + ['{:.2g}']
    return '#{}: '.format(draw) + ', '.join('${}$={}'.format(n, f.format(v)) for n, f, v in zip(CONTEXT_TEX, fmt, values))


def plot_spec_draws(path, fs, S_by_draw, contexts, draws, clip_val=CLIP_VAL):
    '''

    spec_draws.png: 2 x 5 panels, each every realization of one hyperprior draw as a line of max(S_gw, clip_val)
    over the LISA noise and the floor; unused panels are hidden.

    Arguments
    ------------------------------
    path : str
    	Output file.
    fs : numpy.ndarray
    	(Nf',) model bin frequencies [Hz].
    S_by_draw : list of numpy.ndarray
    	Per draw, (n_real, Nf') S_gw of its realizations [1/Hz]; at most N_PANELS draws.
    contexts : numpy.ndarray
    	(n, 8) each draw's context, flows.data.CONTEXT_NAMES order.
    draws : numpy.ndarray
    	(n,) each draw's index, for the titles.
    clip_val : float
    	Floor of the plotted S_gw [1/Hz]. (Default: CLIP_VAL)

    Returns
    ------------------------------
    None

    '''
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(5, 2, figsize=(11, 14), sharex=True, sharey=True)
    for j, ax in enumerate(axes.flat):
        if j >= len(S_by_draw):
            ax.set_visible(False)
            continue
        _noise_and_floor(ax, clip_val)
        for k, S in enumerate(S_by_draw[j]):
            ax.plot(fs, np.maximum(S, clip_val), color=COLOR, alpha=0.6, lw=0.8,
                    label='realizations' if k == 0 else None, zorder=2)
        ax.set_title(context_title(int(draws[j]), contexts[j]), fontsize=7.5)
        if j == 0:
            ax.legend(fontsize=8)
    ax = axes.flat[0]
    ax.set_xlim(FMIN, FMAX)
    ax.set_ylim(bottom=0.5*clip_val)
    for ax in axes[-1]:
        ax.set_xlabel('f [Hz]')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$S_{\rm GW}$ [1/Hz]')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_plots(ts, plot_dir, clip_val=CLIP_VAL, seed=0):
    '''

    Write spec_range.png and spec_draws.png for a training set; the draws are min(10, n_draws) hyperprior
    draws chosen at random with seed (rows grouped by TrainingSet.draw_index).

    Arguments
    ------------------------------
    ts : flows.data.TrainingSet
    	The training set.
    plot_dir : str
    	Output directory, created if needed.
    clip_val : float
    	Floor of the plotted S_gw [1/Hz]. (Default: CLIP_VAL)
    seed : int
    	Seed of the draw choice. (Default: 0)

    Returns
    ------------------------------
    paths : list of str
    	The two figures.

    '''
    import matplotlib
    matplotlib.use('Agg')
    from pelargir.utils import set_style
    set_style()
    os.makedirs(plot_dir, exist_ok=True)
    S = np.asarray(ts.psd)
    paths = [os.path.join(plot_dir, 'spec_range.png'), os.path.join(plot_dir, 'spec_draws.png')]
    plot_spec_range(paths[0], ts.fs, S, clip_val)

    draw_index = ts.draw_index
    all_draws = np.unique(draw_index)
    draws = np.sort(np.random.default_rng(seed).choice(all_draws, size=min(N_PANELS, all_draws.size), replace=False))
    ## rows of a draw share its context
    rows = [np.flatnonzero(draw_index == d) for d in draws]
    plot_spec_draws(paths[1], ts.fs, [S[r] for r in rows], np.stack([ts.context[r[0]] for r in rows]), draws,
                    clip_val)
    return paths


def main(args):
    '''

    Load a training set and write its plots.

    Arguments
    ------------------------------
    args : argparse.Namespace
    	Parsed arguments (see cli).

    Returns
    ------------------------------
    None

    '''
    setup_logging(args.verbose, args.quiet)
    from pelargir.flows import data as fd
    with timed(logger, f"loading {args.training_set}"):
        ts = fd.TrainingSet.load(args.training_set)
    plot_dir = default_plot_dir(args.training_set) if args.plot_dir is None else args.plot_dir
    paths = make_plots(ts, plot_dir, args.clip_val, args.seed)
    print("wrote {}".format(', '.join(paths)))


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
    parser.add_argument('training_set', type=str)
    parser.add_argument('--plot_dir', type=str, default=None, help="Output directory. Default: <stem>_plots/ beside "
                                                                   "the training set.")
    parser.add_argument('--clip_val', type=float, default=CLIP_VAL,
                        help="S_gw floor of the plots [1/Hz]; values at or below it (zeros included) sit on it.")
    parser.add_argument('--seed', type=int, default=0, help="Seed of the 10 draws shown in spec_draws.png.")
    add_verbosity_args(parser)
    main(parser.parse_args(argv))


if __name__ == '__main__':
    cli()
