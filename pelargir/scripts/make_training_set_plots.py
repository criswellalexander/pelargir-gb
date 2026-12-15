"""
Diagnostic plots of a flow training set (flows.data.TrainingSet), run by pelargir-make-flow-set once the
set is saved, or on its own on any saved set:

  spec_range.png   median and central 95% of S_gw over every row (all draws and realizations pooled), over
                   the LISA noise, with the fraction of rows on the floor per bin below
  spec_draws.png   2 x 5 panels, each every realization of one seeded-random hyperprior draw
  nres_range.png   median and central 95% of the resolved count N_res per model bin over every row
  nres_draws.png   2 x 5 panels (the draws of spec_draws.png), each realization's N_res per bin as a step histogram
  fiducial_sgw.png   every realization's S_gw for the draw nearest the paper's fiducial case (FIDUCIAL_CONTEXT;
                     distance in units of each hyperprior's standard deviation), as a spec_draws.png panel
  fiducial_nres.png  the same draw's N_res per bin, as an nres_draws.png panel

S_gw is plotted as max(S_gw, clip_val): values at or below clip_val (exact zeros included) sit on a dotted
floor line, so zero-foreground bins stay visible on the log axis. N_res is plotted on a linear axis. Every
figure spans 0.1-10 mHz on a log frequency axis. The N_res figures are labelled with the total N_res across
the band, median and central 95% (nearest-rank percentiles) over all rows or over a draw's realizations.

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
## Table 1 of arXiv:2604.03390, with the toy-data rho_thresh = 7 and lambda_tot = 1e7 (CONTEXT_NAMES order)
FIDUCIAL_CONTEXT = np.array([0.6, 0.15, 3.31, 0.75, 0.33, 0.5, 7.0, 7.0])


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


def _noise_and_floor(ax, clip_val, fmin=FMIN, fmax=FMAX, floor=True):
    '''Draw the smooth LISA noise on [fmin, fmax] (dashed black, lowest z-order) and, if floor, the dotted floor line.'''
    from pelargir.utils import lisa_noise_psd
    f = np.geomspace(fmin, fmax, 2000)
    ax.loglog(f, lisa_noise_psd(f, cpu=True), ls='--', color='k', lw=1.0, label='LISA noise', zorder=0)
    if floor:
        ax.axhline(clip_val, color='0.3', ls=':', lw=1,
                   label=r'floor ($S_{\rm GW} \leq$ ' + '{:.0e})'.format(clip_val), zorder=1)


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


def context_label(context):
    '''

    Compact one-line TeX list of all 8 context values.

    Arguments
    ------------------------------
    context : numpy.ndarray
    	(8,) context, flows.data.CONTEXT_NAMES order (the last is log10 lambda_tot).

    Returns
    ------------------------------
    label : str
    	e.g. "$\\mu_m$=0.62, ..., $\\lambda$=1.2e+07".

    '''
    values = list(context[:-1]) + [10**context[-1]]
    fmt = ['{:.2f}']*7 + ['{:.2g}']
    return ', '.join('${}$={}'.format(n, f.format(v)) for n, f, v in zip(CONTEXT_TEX, fmt, values))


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
    return '#{}: '.format(draw) + context_label(context)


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


def total_nres_label(N, ax):
    '''

    Write N_res = median^{+upper}_{-lower} of the total resolved count across the band in the upper left of ax:
    the median and central 95% interval over rows, as offsets from the median. Percentiles use
    method='nearest', so all three are counts of actual rows (no interpolation).

    Arguments
    ------------------------------
    N : numpy.ndarray
    	(R, Nf') N_res per bin per row; each row's total is its sum over bins.
    ax : matplotlib.axes.Axes
    	Axes to label.

    Returns
    ------------------------------
    None

    '''
    lo, med, hi = np.percentile(np.sum(N, axis=1), [2.5, 50, 97.5], method='nearest')
    ax.text(0.03, 0.95, r'$N_{{\rm res}} = {:d}^{{+{:d}}}_{{-{:d}}}$'.format(int(med), int(hi - med), int(med - lo)),
            transform=ax.transAxes, ha='left', va='top', fontsize=11)


def plot_nres_range(path, fs, N):
    '''

    nres_range.png: the median and central 95% interval of the resolved count per model bin over every row
    (log frequency, linear count axis), labelled with the total N_res across the band (total_nres_label).

    Arguments
    ------------------------------
    path : str
    	Output file.
    fs : numpy.ndarray
    	(Nf',) model bin frequencies [Hz].
    N : numpy.ndarray
    	(R, Nf') N_res per bin per row.

    Returns
    ------------------------------
    None

    '''
    import matplotlib.pyplot as plt
    q = np.percentile(N, [2.5, 50, 97.5], axis=0)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.fill_between(fs, q[0], q[2], color=COLOR, alpha=0.6, lw=0, label='95% interval', zorder=2)
    ax.plot(fs, q[1], color=COLOR, label='median', zorder=3)
    ax.set_xscale('log')
    ax.set_xlim(FMIN, FMAX)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('f [Hz]')
    ax.set_ylabel(r'$N_{\rm res}$ per bin')
    ax.set_title('{} training realizations'.format(N.shape[0]), fontsize=12)
    ## the total-count label takes the upper left
    total_nres_label(N, ax)
    ax.legend(fontsize=9, loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_nres_draws(path, fs, N_by_draw, contexts, draws):
    '''

    nres_draws.png: 2 x 5 panels, each a histogram in frequency of one hyperprior draw's resolved binaries, every
    realization's N_res per bin as a step line; the count axes are not shared (N_res spans ~100x over the
    lambda_tot prior), and unused panels are hidden. Each panel is labelled with its draw's total N_res across the
    band over its realizations (total_nres_label).

    Arguments
    ------------------------------
    path : str
    	Output file.
    fs : numpy.ndarray
    	(Nf',) model bin frequencies [Hz].
    N_by_draw : list of numpy.ndarray
    	Per draw, (n_real, Nf') N_res per bin of its realizations; at most N_PANELS draws.
    contexts : numpy.ndarray
    	(n, 8) each draw's context, flows.data.CONTEXT_NAMES order.
    draws : numpy.ndarray
    	(n,) each draw's index, for the titles.

    Returns
    ------------------------------
    None

    '''
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(5, 2, figsize=(11, 14), sharex=True)
    for j, ax in enumerate(axes.flat):
        if j >= len(N_by_draw):
            ax.set_visible(False)
            continue
        for k, N in enumerate(N_by_draw[j]):
            ax.step(fs, N, where='mid', color=COLOR, alpha=0.6, lw=0.8, label='realizations' if k == 0 else None)
        ax.set_ylim(bottom=0)
        ax.set_title(context_title(int(draws[j]), contexts[j]), fontsize=7.5)
        ## over this draw's few realizations the 95% interval is close to their min-max
        total_nres_label(N_by_draw[j], ax)
        if j == 0:
            ax.legend(fontsize=8, loc='upper right')
    ax = axes.flat[0]
    ax.set_xscale('log')
    ax.set_xlim(FMIN, FMAX)
    for ax in axes[-1]:
        ax.set_xlabel('f [Hz]')
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$N_{\rm res}$ per bin')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def nearest_draw(context, draw_index, target=FIDUCIAL_CONTEXT):
    '''

    The hyperprior draw whose context is nearest target: Euclidean distance with each context dimension in units
    of its flows.data.HYPERPRIOR standard deviation (lambda_tot as log10).

    Arguments
    ------------------------------
    context : numpy.ndarray
    	(R, 8) context per row, flows.data.CONTEXT_NAMES order.
    draw_index : numpy.ndarray
    	(R,) draw index per row.
    target : numpy.ndarray
    	(8,) context to match. (Default: FIDUCIAL_CONTEXT)

    Returns
    ------------------------------
    draw : int
    	Draw index of the nearest row.

    '''
    from pelargir.flows import data as fd
    scale = np.array([fd.HYPERPRIOR[k].std() for k in fd.CONTEXT_NAMES])
    dist = np.sum(((np.asarray(context) - target)/scale)**2, axis=1)
    ## rows of a draw share its context, so the nearest row names the draw
    return int(np.asarray(draw_index)[np.argmin(dist)])


def fiducial_title(draw, context):
    '''Title of the fiducial figures: "Fiducial population (<context_title>)".'''
    return 'Fiducial population ({})'.format(context_title(draw, context))


def plot_fiducial_sgw(path, fs, S, context, draw, clip_val=CLIP_VAL):
    '''

    fiducial_sgw.png: every realization of the draw nearest the fiducial case as a line of max(S_gw, clip_val)
    over the LISA noise and the floor (a spec_draws.png panel on its own).

    Arguments
    ------------------------------
    path : str
    	Output file.
    fs : numpy.ndarray
    	(Nf',) model bin frequencies [Hz].
    S : numpy.ndarray
    	(n_real, Nf') S_gw of the draw's realizations [1/Hz].
    context : numpy.ndarray
    	(8,) the draw's context, flows.data.CONTEXT_NAMES order.
    draw : int
    	The draw's index, for the title.
    clip_val : float
    	Floor of the plotted S_gw [1/Hz]. (Default: CLIP_VAL)

    Returns
    ------------------------------
    None

    '''
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    _noise_and_floor(ax, clip_val)
    for k, s in enumerate(S):
        ax.plot(fs, np.maximum(s, clip_val), color=COLOR, alpha=0.6, lw=0.8,
                label='realizations' if k == 0 else None, zorder=2)
    ax.set_xlim(FMIN, FMAX)
    ax.set_ylim(bottom=0.5*clip_val)
    ax.set_xlabel('f [Hz]')
    ax.set_ylabel(r'$S_{\rm GW}$ [1/Hz]')
    ax.set_title(fiducial_title(draw, context), fontsize=7)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fiducial_nres(path, fs, N, context, draw):
    '''

    fiducial_nres.png: every realization's N_res per bin of the draw nearest the fiducial case as a step line,
    labelled with its total N_res across the band (an nres_draws.png panel on its own).

    Arguments
    ------------------------------
    path : str
    	Output file.
    fs : numpy.ndarray
    	(Nf',) model bin frequencies [Hz].
    N : numpy.ndarray
    	(n_real, Nf') N_res per bin of the draw's realizations.
    context : numpy.ndarray
    	(8,) the draw's context, flows.data.CONTEXT_NAMES order.
    draw : int
    	The draw's index, for the title.

    Returns
    ------------------------------
    None

    '''
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for k, n in enumerate(N):
        ax.step(fs, n, where='mid', color=COLOR, alpha=0.6, lw=0.8, label='realizations' if k == 0 else None)
    ax.set_xscale('log')
    ax.set_xlim(FMIN, FMAX)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('f [Hz]')
    ax.set_ylabel(r'$N_{\rm res}$ per bin')
    ax.set_title(fiducial_title(draw, context), fontsize=7)
    total_nres_label(N, ax)
    ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_plots(ts, plot_dir, clip_val=CLIP_VAL, seed=0):
    '''

    Write spec_range.png, spec_draws.png, nres_range.png, nres_draws.png, fiducial_sgw.png and fiducial_nres.png
    for a training set; both draw figures show the same min(10, n_draws) hyperprior draws, chosen at random with
    seed, and the fiducial figures the draw nearest FIDUCIAL_CONTEXT (rows grouped by TrainingSet.draw_index).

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
    	The six figures: spec_range, spec_draws, nres_range, nres_draws, fiducial_sgw, fiducial_nres.

    '''
    import matplotlib
    matplotlib.use('Agg')
    from pelargir.utils import set_style
    set_style()
    os.makedirs(plot_dir, exist_ok=True)
    S, N = np.asarray(ts.psd), np.asarray(ts.nres_f)
    paths = [os.path.join(plot_dir, name + '.png') for name in ('spec_range', 'spec_draws', 'nres_range', 'nres_draws',
                                                                'fiducial_sgw', 'fiducial_nres')]

    draw_index = ts.draw_index
    all_draws = np.unique(draw_index)
    draws = np.sort(np.random.default_rng(seed).choice(all_draws, size=min(N_PANELS, all_draws.size), replace=False))
    ## rows of a draw share its context
    rows = [np.flatnonzero(draw_index == d) for d in draws]
    contexts = np.stack([ts.context[r[0]] for r in rows])

    plot_spec_range(paths[0], ts.fs, S, clip_val)
    plot_spec_draws(paths[1], ts.fs, [S[r] for r in rows], contexts, draws, clip_val)
    plot_nres_range(paths[2], ts.fs, N)
    plot_nres_draws(paths[3], ts.fs, [N[r] for r in rows], contexts, draws)

    d_fid = nearest_draw(ts.context, draw_index)
    r = np.flatnonzero(draw_index == d_fid)
    logger.info("draw %d is nearest the fiducial case: %s", d_fid, context_title(d_fid, ts.context[r[0]]))
    plot_fiducial_sgw(paths[4], ts.fs, S[r], ts.context[r[0]], d_fid, clip_val)
    plot_fiducial_nres(paths[5], ts.fs, N[r], ts.context[r[0]], d_fid)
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
