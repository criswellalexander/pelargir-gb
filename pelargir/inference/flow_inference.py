"""
Inference with the flow emulator on the toy model (arXiv:2604.03390, Sec. 4): a toy dataset on the
emulator's grid, the hierarchical flow-emulator prior, and the log posterior built on it that every
sampler shares.

The flow is the population model: it gives p(N_res per band, S_gw per bin | Lambda, rho_thresh,
lambda_tot), replacing the semi-analytic estimators and their NegBin and t marginals (Eqs. A8, B8).
S_gw is therefore a latent sampled alongside the eight context parameters, as the flows' own
variable y = log10(S_gw + C) per bin (flows.data; C = the emulator's floor, NOISE_FLOOR, or 0 for
v2 emulators, where y = log10 S_gw), with S_gw = 10**y - C above the slab top
x_top = log10(C + S_cut) and 0 at or below it (flows.data.unshift; S_cut = cutoff_frac*C, 0 for 'offset'
emulators, so x_top = log10 C): y in the slab the flows dequantize S_gw <= S_cut into, or under it, is
S_gw = 0, so the samplers reach zero-foreground bins and P(S_gw = 0) = P(S_gw <= S_cut) is the posterior
mass there. For 'offset-cutoff' S_gw jumps from 0 to S_cut at x_top (as the flow was trained); the data
term steps by at most ~ln(1 + S_cut/S_n)/sigma^2 * |ln d - ln S_n| there, which the samplers' Metropolis
steps correct (HMC only loses acceptance on trajectories that cross it). With the hyperprior on the
context, the flow density of y is a hierarchical prior over (theta, y): the hierarchical
flow-emulator prior (FlowPosterior.ln_flow_prior). The resolved-GB state (N_res, theta_i) is fixed.
The log posterior over (theta, y) is

    ln pi(theta)                                    hyperprior (flows.data.HYPERPRIOR)        } hierarchical
  + ln p(N_res, y | theta)                          flow density of y (no S_gw Jacobian)     } flow-emulator prior
  + ln L(d | S_gw)                                  log-normal data likelihood, natural-log width sigma
  + ln sum_i pi(theta_i | Lambda) p(res | theta_i)  resolved binaries (Eq. 20), the step in SNR
                                                    smoothed by a logistic of width w

For a C = 0 (v2) emulator this is the posterior in log10 S_gw, ln p(N_res, S_gw | theta) + sum ln(S_gw ln 10).

The data follow run_pelargir: d is the unperturbed S_gw + S_n and sigma (0.1) is a natural-log
width. Every function is pure JAX, batched over rows (Eryn walkers) and differentiable (HMC).
"""
import json
import logging
from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple

import numpy as np

from .. import backend

jax = backend.import_jax()
import jax.numpy as jnp
from jax.scipy.special import gammaln, logsumexp, ndtr

from ..flows import data as fd
from ..flows import flax_base as ff
from . import jax_likelihood as jl
from ..sim import jax_population as jp
from ..log_utils import progress_bar

logger = logging.getLogger('pelargir')

## Table 1 of arXiv:2604.03390 (the paper's toy-model truth)
FIDUCIAL = (0.6, 0.15, 3.31, 0.75, 0.33, 0.5)


# =============================================================================
# Toy dataset
# =============================================================================

@dataclass
class ToyData:
    '''

    A toy-model dataset on the flow grid: the observed total PSD, the fixed resolved-GB state, and
    the truth it was simulated from.

    Arguments
    ------------------------------
    fbins : numpy.ndarray
    	(Nf,) model bin centres; bin 0 is the below-band catch-all, so fbins[1:] is modelled.
    data_psd : numpy.ndarray
    	(Nf-1,) observed total PSD d on fbins[1:] [1/Hz], the unperturbed S_gw + S_n (as run_pelargir).
    sigma : float
    	Natural-log width of the log-normal data likelihood.
    noise_psd : numpy.ndarray
    	(Nf-1,) instrumental noise PSD S_n on fbins[1:] [1/Hz].
    nres_f : numpy.ndarray
    	(Nf-1,) resolved count in each modelled bin.
    theta_res : numpy.ndarray
    	(N_res, 4) resolved binaries' (m_1 [Msun], m_2 [Msun], d_L [kpc], a [AU]), modelled bins only.
    truth_theta : numpy.ndarray
    	(8,) true context, flows.data.CONTEXT_NAMES order.
    truth_S : numpy.ndarray
    	(Nf-1,) true foreground PSD S_gw on fbins[1:] [1/Hz].
    meta : dict
    	Seed, drawn N_tot, conventions and n_bins_thresh, the nominal (thresholding) bin count heterodyned
    	onto fbins (absent in older files: thresholded on fbins). (Default: {})

    Returns
    ------------------------------
    None

    '''
    fbins: np.ndarray
    data_psd: np.ndarray
    sigma: float
    noise_psd: np.ndarray
    nres_f: np.ndarray
    theta_res: np.ndarray
    truth_theta: np.ndarray
    truth_S: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def fs(self):
        return self.fbins[1:]

    def N_bands(self, bands):
        '''

        Observed resolved counts per band.

        Arguments
        ------------------------------
        bands : list of flows.data.FrequencyBand
        	Bands on fbins[1:] (e.g. an emulator's).

        Returns
        ------------------------------
        N_bands : numpy.ndarray
        	(n_bands,) resolved count in each band.

        '''
        return np.array([self.nres_f[b.slice].sum() for b in bands], dtype=np.float64)

    def save(self, path):
        np.savez(path, fbins=self.fbins, data_psd=self.data_psd, sigma=self.sigma, noise_psd=self.noise_psd,
                 nres_f=self.nres_f, theta_res=self.theta_res, truth_theta=self.truth_theta, truth_S=self.truth_S,
                 meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d['fbins'], d['data_psd'], float(d['sigma']), d['noise_psd'], d['nres_f'], d['theta_res'],
                   d['truth_theta'], d['truth_S'], json.loads(str(d['meta'])))


def simulate_toy_data(theta6=FIDUCIAL, rho_thresh=7.0, lambda_tot=1e6, fbins=None, seed=150914, sigma=0.1,
                      n_bins_thresh=None):
    '''

    Simulate one galaxy with the JAX forward model (the training set's constants) and build the toy
    dataset: N_tot ~ Poisson(lambda_tot), the thresholded foreground and resolved counts, and the
    resolved binaries' true parameters as the fixed state. The galaxy is thresholded on n_bins_thresh
    nominal bins and heterodyned onto fbins, as the training set: N_res summed, S_gw and S_n averaged over
    each model bin's nominal bins, and theta_res collated by model bin. The draw doesn't depend on the grid.

    Arguments
    ------------------------------
    theta6 : sequence of float
    	True Lambda, GalacticBinaryPrior.pop_params order. (Default: FIDUCIAL, Table 1)
    rho_thresh : float
    	True SNR threshold. (Default: 7.0)
    lambda_tot : float
    	Rate of N_tot ~ Poisson(lambda_tot). (Default: 1e6, the N of arXiv:2604.03390 Sec. IV)
    fbins : numpy.ndarray or None
    	Model bin centres; None uses flows.data.model_fbins(). (Default: None)
    seed : int
    	Seed of N_tot and the galaxy draw. (Default: 150914)
    sigma : float
    	Natural-log width of the data likelihood (run_pelargir's --logsigma). (Default: 0.1)
    n_bins_thresh : int or None
    	Nominal (thresholding) bin count, a multiple of the model bin count; None thresholds on fbins. (Default: None)

    Returns
    ------------------------------
    data : ToyData
    	The dataset.

    '''
    fbins = fd.model_fbins() if fbins is None else np.asarray(fbins, dtype=np.float64)
    ## threshold on the nominal grid; everything below is heterodyned onto fbins
    fbins_t, r = fd.thresh_fbins(fbins, n_bins_thresh)
    consts, bounds = fd._forward_consts(fbins_t)
    edges, noise, rx, duration, duration_eff = consts
    k_N, k_gal = jax.random.split(jax.random.key(seed))
    N_tot = int(jax.random.poisson(k_N, lambda_tot))
    theta = np.asarray(theta6, dtype=np.float64).reshape(1, 6)
    _, fg, mask, nres_f = jp.jax_forward_model(k_gal, theta, np.full((1, 1), N_tot), bounds, edges, noise, rx, duration,
                                               duration_eff, snr_thresh=rho_thresh, return_mask=True,
                                               return_nres_f=True)
    ## galaxy 0 of the call, as the forward model drew it (the PopModel convention)
    draw = np.asarray(jp.sample_galaxy_draw(k_gal, 0, theta[0], N_tot, bounds))
    resolved = np.asarray(mask)[:N_tot]
    A, f = (np.asarray(x) for x in jp.amp_freq(jnp.asarray(draw[:, resolved])))
    ## bin-0 (below-band) resolved sources are not modelled by the flow, so they leave the state
    k_t = np.digitize(f, edges)
    in_band = k_t >= 1
    ## nominal bin k_t >= 1 lies in model bin (k_t - 1)//r + 1; collate theta_res by it (stable within a bin)
    order = np.argsort((k_t[in_band] - 1)//r, kind='stable')
    theta_res = draw[:, resolved][:, in_band].T[order]
    nres_f = jp.heterodyne(np.asarray(nres_f), r, np)[1:].astype(np.int64)
    if theta_res.shape[0] != nres_f.sum():
        raise RuntimeError("resolved state has {} binaries but the modelled bins hold {}".format(
            theta_res.shape[0], nres_f.sum()))
    ## summed nominal power over the model bin width (duration_eff/r) is the mean nominal PSD; S_n is averaged to match
    S_true = jp.heterodyne(np.asarray(fg), r, np)[1:]*(duration_eff/r)
    noise_m = jp.heterodyne(np.asarray(noise), r, np)[1:]/r
    truth = np.concatenate([theta[0], [rho_thresh, np.log10(lambda_tot)]])
    meta = dict(seed=seed, N_tot=N_tot, lambda_tot=lambda_tot, data="unperturbed S_gw + S_n (run_pelargir)",
                sigma="natural-log width (run_pelargir)", duration=duration,
                n_bins_thresh=fd.n_bins_thresh_of(fbins, n_bins_thresh))
    return ToyData(fbins, S_true + noise_m, float(sigma), noise_m, nres_f, theta_res, truth, S_true, meta)


def toy_population(data, bounds, seed=0):
    '''

    The full (resolved + unresolved) binary population of a toy dataset. simulate_toy_data's galaxy is
    deterministic in the dataset's seed, N_tot and true Lambda, so it is rebuilt exactly when the meta has
    them and every resolved binary is in the rebuilt draw. Otherwise (older or hand-made files, or a draw
    that no longer matches) a new realization from the true population is drawn instead, with a warning.

    Arguments
    ------------------------------
    data : ToyData
    	The dataset.
    bounds : tuple
    	(m_min, m_max, a_min, a_max, x0), jax_population.prior_bounds (as simulate_toy_data's).
    seed : int
    	Seed of a new realization's N_tot and galaxy draw (unused for an exact rebuild). (Default: 0)

    Returns
    ------------------------------
    theta_all : numpy.ndarray
    	(N_tot, 4) binaries' (m_1 [Msun], m_2 [Msun], d_L [kpc], a [AU]).
    exact : bool
    	Whether theta_all is the dataset's own realization.

    '''
    theta6 = np.asarray(data.truth_theta[:6], dtype=np.float64)
    if 'seed' in data.meta and 'N_tot' in data.meta:
        ## simulate_toy_data's key split: (N_tot, galaxy)
        _, k_gal = jax.random.split(jax.random.key(int(data.meta['seed'])))
        theta_all = np.asarray(jp.sample_galaxy_draw(k_gal, 0, theta6, int(data.meta['N_tot']), bounds)).T
        ## the resolved state must be a subset of the draw (m_1 values are continuous, so an exact match suffices)
        if np.all(np.isin(data.theta_res[:, 0], theta_all[:, 0])):
            return theta_all, True
        logger.warning("the rebuilt toy galaxy (seed %s) does not contain the dataset's resolved binaries; "
                       "drawing a new realization of the true population instead", data.meta['seed'])
    else:
        logger.warning("the dataset's meta has no seed or N_tot, so its galaxy can't be rebuilt; drawing a new "
                       "realization of the true population instead")
    k_N, k_gal = jax.random.split(jax.random.key(seed))
    N_tot = int(data.meta['N_tot']) if 'N_tot' in data.meta else int(jax.random.poisson(k_N, 10**data.truth_theta[7]))
    return np.asarray(jp.sample_galaxy_draw(k_gal, 0, theta6, N_tot, bounds)).T, False


# =============================================================================
# Hyperprior
# =============================================================================

def _prior_spec():
    '''

    The flows.data.HYPERPRIOR entries as (kind, parameters) in CONTEXT_NAMES order, for the JAX logpdf.

    Arguments
    ------------------------------
    None

    Returns
    ------------------------------
    spec : list of tuple
    	('uniform', lo, hi), ('invgamma', a) or ('truncnorm', lo, hi, loc, scale) per parameter.

    '''
    spec = []
    for name in fd.CONTEXT_NAMES:
        d = fd.HYPERPRIOR[name]
        loc, scale = d.kwds.get('loc', 0.0), d.kwds.get('scale', 1.0)
        kind = d.dist.name
        if kind == 'uniform':
            spec.append(('uniform', loc, loc + scale))
        elif kind == 'invgamma' and loc == 0.0 and scale == 1.0:
            spec.append(('invgamma', d.args[0]))
        elif kind == 'truncnorm':
            a, b = d.args
            spec.append(('truncnorm', loc + a*scale, loc + b*scale, loc, scale))
        else:
            raise NotImplementedError("no JAX logpdf for hyperprior {} ({})".format(name, kind))
    return spec


_PRIOR = _prior_spec()


def log_hyperprior(theta):
    '''

    log of flows.data.HYPERPRIOR (independent parameters), -inf outside its support.

    Arguments
    ------------------------------
    theta : jax.Array
    	(M, 8) contexts, flows.data.CONTEXT_NAMES order.

    Returns
    ------------------------------
    ln_prior : jax.Array
    	(M,) log prior density.

    '''
    total = 0.0
    for j, p in enumerate(_PRIOR):
        x = theta[:, j]
        if p[0] == 'uniform':
            lp = jnp.where((x >= p[1]) & (x <= p[2]), -np.log(p[2] - p[1]), -jnp.inf)
        elif p[0] == 'invgamma':
            a = p[1]
            xs = jnp.where(x > 0, x, 1.0)
            lp = jnp.where(x > 0, -(a + 1)*jnp.log(xs) - 1/xs - gammaln(a), -jnp.inf)
        else:
            lo, hi, loc, scale = p[1:]
            z = (x - loc)/scale
            ## log of the normal's mass on [lo, hi]
            ln_mass = jnp.log(ndtr((hi - loc)/scale) - ndtr((lo - loc)/scale))
            lp = jnp.where((x >= lo) & (x <= hi), -0.5*z**2 - 0.5*np.log(2*np.pi) - np.log(scale) - ln_mass, -jnp.inf)
        total = total + lp
    return total


# =============================================================================
# Log posterior
# =============================================================================

class PosteriorConsts(NamedTuple):
    '''Data-side constants of FlowPosterior (device arrays), passed to its jitted functions.'''
    N_bands: object    ## (n_bands,) observed resolved counts per band
    ln_d: object       ## (Nf',) log of the observed total PSD
    noise: object      ## (Nf',) noise PSD S_n
    sigma: float       ## natural-log width of the data likelihood
    res_T_rx_A2: object  ## (N_res,) T rx_k A_i^2 of each resolved binary
    res_k: object      ## (N_res,) index into fbins[1:] of each resolved binary's bin
    theta_res: object  ## (N_res, 4) resolved binaries' (m_1, m_2, d_L, a)
    bounds: tuple      ## jax_population.prior_bounds
    floor: float = 0.0  ## C of y = log10(S_gw + C), the emulator's (0 for v2 emulators)
    cutoff_frac: float = 0.0  ## the emulator's S_cut/C (0 for 'offset' emulators)


def _ln_flow(models, transforms, ctx_transforms, theta, y, N_bands, slices, n_quad):
    '''

    Flow density of (N_res per band, y = log10(S_gw + C)) given theta: the flows' own variable, so no
    S_gw Jacobian (for C = 0 it equals the density of S_gw times the Jacobian of y = log10 S_gw).

    Arguments
    ------------------------------
    models, transforms, ctx_transforms : list
    	Each band's flax model and fitted transforms (passed as arguments, never closed over).
    theta : jax.Array
    	(M, 8) contexts.
    y : jax.Array
    	(M, Nf') log10(S_gw + C).
    N_bands : jax.Array
    	(n_bands,) observed resolved counts per band.
    slices : tuple of tuple
    	Each band's (start, stop) on fbins[1:].
    n_quad : int
    	Gauss-Legendre nodes of the count dequantization.

    Returns
    ------------------------------
    ln_flow : jax.Array
    	(M,) log density in (N_res, y).

    '''
    N = jnp.broadcast_to(N_bands, (theta.shape[0], N_bands.shape[0]))
    total = 0.0
    for j, (lo, hi) in enumerate(slices):
        total = total + ff._log_prob_band_x(models[j], transforms[j], ctx_transforms[j], theta, N[:, j], y[:, lo:hi],
                                            n_quad)
    return total


def _ln_data(y, c):
    '''(M,) log-normal data likelihood of S_gw = unshift(y) (0 at or below x_top): -sum (ln d - ln(S_gw + S_n))^2 / (2 sigma^2).'''
    S = fd.unshift(y, c.floor, jnp, c.cutoff_frac)
    return -jnp.sum((c.ln_d - jnp.log(S + c.noise))**2, axis=1)/(2*c.sigma**2)


def _ln_res(theta, y, c, width):
    '''

    Resolved-GB term (Eq. 20), log sum_i pi(theta_i | Lambda) p(res | theta_i, S_gw), with
    p(res) = sigmoid((rho_i - rho_thresh)/width), or the exact step if width is None.

    Arguments
    ------------------------------
    theta : jax.Array
    	(M, 8) contexts (Lambda and rho_thresh are used).
    y : jax.Array
    	(M, Nf') log10(S_gw + C).
    c : PosteriorConsts
    	Constants of the fixed state.
    width : float or None
    	Logistic width in SNR; None for the step function.

    Returns
    ------------------------------
    ln_res : jax.Array
    	(M,) the term.

    '''
    ## SNR of each fixed binary against the noise plus this foreground, as jax_likelihood.res_prob
    S = fd.unshift(y[:, c.res_k], c.floor, jnp, c.cutoff_frac)
    rho = jnp.sqrt(c.res_T_rx_A2[None, :]/(c.noise[c.res_k][None, :] + S))                    ## (M, N_res)
    lp = jl.gb_log_prior(c.theta_res, theta[:, :6], c.bounds).T                              ## (M, N_res)
    z = rho - theta[:, 6:7]
    if width is None:
        return logsumexp(lp, b=(z >= 0).astype(lp.dtype), axis=1)
    return logsumexp(lp + jax.nn.log_sigmoid(z/width), axis=1)


@partial(jax.jit, static_argnames=('slices', 'n_quad', 'width'))
def _terms(models, transforms, ctx_transforms, c, theta, y, slices, n_quad, width):
    '''Every term of the log posterior, each (M,), as a dict.'''
    return dict(prior=log_hyperprior(theta),
                flow=_ln_flow(models, transforms, ctx_transforms, theta, y, c.N_bands, slices, n_quad),
                data=_ln_data(y, c), res=_ln_res(theta, y, c, width))


def _ln_post(models, transforms, ctx_transforms, c, theta, y, slices, n_quad, width):
    t = _terms(models, transforms, ctx_transforms, c, theta, y, slices, n_quad, width)
    total = t['flow'] + t['data'] + t['res']
    ## outside the prior's support the other terms may be NaN
    return jnp.where(jnp.isfinite(t['prior']), t['prior'] + total, -jnp.inf)


_ln_post_jit = jax.jit(_ln_post, static_argnames=('slices', 'n_quad', 'width'))


@partial(jax.jit, static_argnames=('slices', 'n_quad'))
def _ln_flow_prior(models, transforms, ctx_transforms, c, theta, y, slices, n_quad):
    '''(M,) the hierarchical flow-emulator prior: hyperprior + flow density of y.'''
    lp = log_hyperprior(theta)
    total = lp + _ln_flow(models, transforms, ctx_transforms, theta, y, c.N_bands, slices, n_quad)
    return jnp.where(jnp.isfinite(lp), total, -jnp.inf)


@partial(jax.jit, static_argnames=('width',))
def _ln_data_res(c, theta, y, width):
    '''(M,) data and resolved-GB terms (no flow evaluation).'''
    return _ln_data(y, c) + _ln_res(theta, y, c, width)


@partial(jax.jit, static_argnames=('nth', 'slices', 'n_quad', 'width'))
def _hessian(models, transforms, ctx_transforms, c, x, nth, slices, n_quad, width):
    '''Hessian of ln_post at one point x = (theta, y) concatenated.'''
    one = lambda v: _ln_post(models, transforms, ctx_transforms, c, v[None, :nth], v[None, nth:], slices, n_quad, width)[0]
    return jax.hessian(one)(x)


@partial(jax.jit, static_argnames=('slices', 'n_quad', 'width'))
def _conditional_hessians(models, transforms, ctx_transforms, c, theta, y, slices, n_quad, width):
    '''y-Hessians at one point of ln_flow_prior and of ln_data_res, which tempering weights separately.'''
    prior = lambda v: _ln_flow_prior(models, transforms, ctx_transforms, c, theta[None], v[None], slices, n_quad)[0]
    like = lambda v: _ln_data_res(c, theta[None], v[None], width)[0]
    return jax.hessian(prior)(y), jax.hessian(like)(y)


@partial(jax.jit, static_argnames=('slices', 'n_quad', 'width'))
def _ln_like(models, transforms, ctx_transforms, c, theta, y, slices, n_quad, width):
    t = _terms(models, transforms, ctx_transforms, c, theta, y, slices, n_quad, width)
    return t['flow'] + t['data'] + t['res']


@partial(jax.jit, static_argnames=('slices', 'n_quad', 'width'))
def _value_and_grad(models, transforms, ctx_transforms, c, theta, y, slices, n_quad, width):
    one = lambda th, yy: _ln_post(models, transforms, ctx_transforms, c, th[None], yy[None], slices, n_quad, width)[0]
    return jax.value_and_grad(one, argnums=(0, 1))(theta, y)


class FlowPosterior:
    '''

    The toy model's log posterior over theta (the flow's eight context parameters) and y = log10(S_gw + C)
    (one per modelled bin; C = the emulator's floor; S_gw = 0 at or below x_top = log10(C + S_cut), S_cut the
    emulator's cutoff), given a flax flow emulator and a ToyData. All methods are jitted and
    batched over rows; the emulator's parameters are passed to the jitted functions as arguments.

    Arguments
    ------------------------------
    emulator : flax_base.BandedFlowEmulator
    	The population model.
    data : ToyData
    	Dataset on the emulator's grid.
    width : float
    	Logistic width (SNR) replacing the step in the resolved-GB term. (Default: 0.1)
    n_quad : int
    	Gauss-Legendre nodes of the flow's count dequantization. (Default: 32)
    duration : float
    	Observation time [s] of the resolved binaries' SNR (the flow's training value). (Default: flows.data.DURATION)

    Returns
    ------------------------------
    None

    '''

    def __init__(self, emulator, data, width=0.1, n_quad=32, duration=fd.DURATION):
        if not isinstance(emulator, ff.BandedFlowEmulator):
            raise TypeError("FlowPosterior needs a flax emulator (flax_base.BandedFlowEmulator)")
        if not np.allclose(emulator.fbins, data.fbins, rtol=1e-12, atol=0):
            raise ValueError("the emulator and the data are on different frequency grids")
        ## both must be heterodyned from the same nominal grid (None: thresholded on fbins itself)
        n_em = fd.n_bins_thresh_of(emulator.fbins, getattr(emulator, 'n_bins_thresh', None))
        n_data = fd.n_bins_thresh_of(data.fbins, data.meta.get('n_bins_thresh'))
        if n_em != n_data:
            raise ValueError("the emulator was trained on {} nominal bins but the data were thresholded on {}".format(
                n_em, n_data))
        self.emulator, self.data = emulator, data
        ## C of y = log10(S_gw + C), shared by every band (0 for v2 emulators, y = log10 S_gw)
        self.floor = emulator.floor
        ## S_cut/C: S_gw = 0 at or below x_top = log10(C + S_cut) (0 for 'offset' emulators: x_top = log10 C)
        self.cutoff_frac = emulator.cutoff_frac
        self.width, self.n_quad, self.duration = float(width), int(n_quad), float(duration)
        self.models = [f.model for f in emulator.flows]
        self.transforms = [f.transform for f in emulator.flows]
        self.ctx_transforms = [f.context_transform for f in emulator.flows]
        self.slices = tuple((b.start, b.stop) for b in emulator.bands)

        consts, bounds = fd._forward_consts(data.fbins)
        edges, _, rx = consts[:3]
        Nf = edges.shape[0]
        A, f = (np.asarray(x) for x in jp.amp_freq(jnp.asarray(data.theta_res.T)))
        ## each binary's bin on the full grid, clipped as jax_likelihood.res_prob (bin 0 reads bin 1)
        k = np.clip(np.digitize(f, edges), 1, Nf - 1)
        self.consts = PosteriorConsts(N_bands=jnp.asarray(data.N_bands(emulator.bands)),
                                      ln_d=jnp.asarray(np.log(data.data_psd)), noise=jnp.asarray(data.noise_psd),
                                      sigma=float(data.sigma), res_T_rx_A2=jnp.asarray(duration*rx[k]*A**2),
                                      res_k=jnp.asarray(k - 1), theta_res=jnp.asarray(data.theta_res),
                                      bounds=tuple(float(b) for b in bounds), floor=self.floor,
                                      cutoff_frac=self.cutoff_frac)

    @property
    def truth(self):
        '''(theta, y) of the simulation truth, each with a leading row axis; zero-foreground bins sit at log10 C, and
        true S_gw in (0, S_cut] in (log10 C, x_top], also in the slab (S_gw = 0 to the likelihood).'''
        return (jnp.asarray(self.data.truth_theta)[None],
                jnp.asarray(fd.log10_shifted(self.data.truth_S, self.floor))[None])

    def data_spectrum(self):
        '''

        The data's foreground estimate in y: log10(max(d - S_n, 0) + C), so bins where the data sit at the
        noise are at log10 C (S_gw = 0; estimates up to S_cut are in the slab too); for C = 0, d - S_n <= 0
        falls back to 1e-3 d. The samplers' starting spectrum and the centre of flow_eryn's 'all' box.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        y : numpy.ndarray
        	(Nf',) log10(S_gw + C).

        '''
        d, Sn = self.data.data_psd, self.data.noise_psd
        if self.floor > 0:
            return fd.log10_shifted(np.maximum(d - Sn, 0.0), self.floor)
        return np.log10(np.where(d - Sn > 0, d - Sn, 1e-3*d))

    def _args(self):
        return self.models, self.transforms, self.ctx_transforms, self.consts

    def terms(self, theta, y, width='default'):
        '''

        Each term of the log posterior.

        Arguments
        ------------------------------
        theta : array
        	(M, 8) contexts.
        y : array
        	(M, Nf') log10(S_gw + C).
        width : float, None or 'default'
        	Logistic width of the resolved term; None for the exact step. (Default: 'default', self.width)

        Returns
        ------------------------------
        terms : dict
        	'prior', 'flow' (with the Jacobian of y), 'data' and 'res', each (M,).

        '''
        w = self.width if width == 'default' else width
        return _terms(*self._args(), jnp.atleast_2d(theta), jnp.atleast_2d(y), self.slices, self.n_quad, w)

    def ln_post(self, theta, y):
        '''

        The log posterior density in (theta, y).

        Arguments
        ------------------------------
        theta : array
        	(M, 8) contexts.
        y : array
        	(M, Nf') log10(S_gw + C).

        Returns
        ------------------------------
        ln_post : jax.Array
        	(M,) log posterior, -inf outside the prior's support.

        '''
        return _ln_post_jit(*self._args(), jnp.atleast_2d(theta), jnp.atleast_2d(y), self.slices, self.n_quad,
                            self.width)

    def ln_like(self, theta, y):
        '''

        The log posterior without the hyperprior: flow (with the Jacobian of y), data and resolved terms.

        Arguments
        ------------------------------
        theta : array
        	(M, 8) contexts, inside the prior's support.
        y : array
        	(M, Nf') log10(S_gw + C).

        Returns
        ------------------------------
        ln_like : jax.Array
        	(M,) the sum of the three terms.

        '''
        return _ln_like(*self._args(), jnp.atleast_2d(theta), jnp.atleast_2d(y), self.slices, self.n_quad,
                        self.width)

    def ln_flow_prior(self, theta, y):
        '''

        The hierarchical flow-emulator prior over (theta, y): hyperprior plus flow density (with the
        Jacobian of y). flow_eryn's flow_prior tempering leaves it untempered.

        Arguments
        ------------------------------
        theta : array
        	(M, 8) contexts.
        y : array
        	(M, Nf') log10(S_gw + C).

        Returns
        ------------------------------
        ln_prior : jax.Array
        	(M,) log density, -inf outside the hyperprior's support.

        '''
        return _ln_flow_prior(*self._args(), jnp.atleast_2d(theta), jnp.atleast_2d(y), self.slices, self.n_quad)

    def ln_data_res(self, theta, y):
        '''

        The data and resolved-GB terms alone (the tempered likelihood of flow_eryn's flow_prior option).

        Arguments
        ------------------------------
        theta : array
        	(M, 8) contexts.
        y : array
        	(M, Nf') log10(S_gw + C).

        Returns
        ------------------------------
        ln_like : jax.Array
        	(M,) the two terms' sum.

        '''
        return _ln_data_res(self.consts, jnp.atleast_2d(theta), jnp.atleast_2d(y), self.width)

    def hessian(self, theta, y):
        '''

        Hessian of ln_post at one point, over (theta, y) concatenated.

        Arguments
        ------------------------------
        theta : array
        	(8,) context.
        y : array
        	(Nf',) log10(S_gw + C).

        Returns
        ------------------------------
        H : numpy.ndarray
        	(8 + Nf', 8 + Nf') Hessian.

        '''
        x = jnp.concatenate([jnp.asarray(theta, jnp.float64), jnp.asarray(y, jnp.float64)])
        return np.asarray(_hessian(*self._args(), x, 8, self.slices, self.n_quad, self.width))

    def conditional_hessians(self, theta, y):
        '''

        The two y-Hessians of the conditional of y at fixed theta, kept apart because the tempering
        options weight them differently: H_prior of the hierarchical flow-emulator prior ln_flow_prior
        (flow + Jacobian; the hyperprior is constant in y) and H_like of ln_data_res. Their sum is the y-block of hessian().

        Arguments
        ------------------------------
        theta : array
        	(8,) context.
        y : array
        	(Nf',) log10(S_gw + C).

        Returns
        ------------------------------
        H_prior : numpy.ndarray
        	(Nf', Nf') Hessian of the hierarchical flow-emulator prior in y.
        H_like : numpy.ndarray
        	(Nf', Nf') Hessian of the data + resolved terms in y.

        '''
        Hp, Hl = _conditional_hessians(*self._args(), jnp.asarray(theta, jnp.float64), jnp.asarray(y, jnp.float64),
                                       self.slices, self.n_quad, self.width)
        return np.asarray(Hp), np.asarray(Hl)

    def value_and_grad(self, theta, y):
        '''

        The log posterior at one point and its gradient (for the HMC samplers).

        Arguments
        ------------------------------
        theta : array
        	(8,) context.
        y : array
        	(Nf',) log10(S_gw + C).

        Returns
        ------------------------------
        ln_post : jax.Array
        	Scalar log posterior.
        grads : tuple of jax.Array
        	Gradients with respect to theta (8,) and y (Nf',).

        '''
        return _value_and_grad(*self._args(), jnp.asarray(theta, jnp.float64), jnp.asarray(y, jnp.float64),
                               self.slices, self.n_quad, self.width)


def quadrature_errors(post, theta, y, n_quads=(4, 8, 16, 32, 64), ref=512, n_grad=4, progress=False):
    '''

    How far the log posterior and its gradient move with the number of Gauss-Legendre nodes of the
    flow's count dequantization, against a reference node count, over a set of points.

    Arguments
    ------------------------------
    post : FlowPosterior
    	The posterior (its emulator, data and width are reused).
    theta : numpy.ndarray
    	(M, 8) contexts inside the prior's support.
    y : numpy.ndarray
    	(M, Nf') log10(S_gw + C).
    n_quads : tuple of int
    	Node counts to test. (Default: (4, 8, 16, 32, 64))
    ref : int
    	Reference node count. (Default: 512)
    n_grad : int
    	Rows (the first ones) at which gradients are compared. (Default: 4)
    progress : bool
    	Show a bar over the node counts (each compiles a new posterior). (Default: False)

    Returns
    ------------------------------
    errors : dict
    	Per node count: 'value', the largest |ln_like(n) - ln_like(ref)| over rows [nats], and 'grad',
    	the largest gradient difference relative to the reference gradient's largest component.

    '''
    make = lambda n: FlowPosterior(post.emulator, post.data, width=post.width, n_quad=n, duration=post.duration)
    theta, y = np.atleast_2d(theta), np.atleast_2d(y)
    bar = progress_bar(total=len(n_quads) + 1, desc='quadrature', unit='n_quad', enabled=progress, leave=False)
    bar.set_postfix_str(f"reference n_quad {ref}", refresh=False)
    p_ref = make(ref)
    v_ref = np.asarray(p_ref.ln_like(theta, y))
    g_ref = [np.concatenate([np.asarray(g) for g in p_ref.value_and_grad(theta[i], y[i])[1]]) for i in range(n_grad)]
    bar.update()
    errors = {}
    for n in n_quads:
        bar.set_postfix_str(f"n_quad {n}", refresh=False)
        p = make(n)
        g = [np.concatenate([np.asarray(gg) for gg in p.value_and_grad(theta[i], y[i])[1]]) for i in range(n_grad)]
        errors[int(n)] = dict(value=float(np.max(np.abs(np.asarray(p.ln_like(theta, y)) - v_ref))),
                              grad=float(max(np.max(np.abs(a - b))/np.max(np.abs(b)) for a, b in zip(g, g_ref))))
        bar.update()
    bar.close()
    return errors


def laplace_covariance(post, theta, y, max_std=None):
    '''

    Gaussian (Laplace) covariance of the posterior about a point, -H^-1, made positive definite and
    no wider than max_std in any coordinate: -H is regularized in coordinates scaled by max_std, its
    eigenvalues there floored at 1, so flat directions (e.g. r_bulge) get at most their own cap. Also
    returns the conditional covariances of each block given the other, for Gibbs moves.

    Arguments
    ------------------------------
    post : FlowPosterior
    	The posterior.
    theta : array
    	(8,) context (e.g. the MAP).
    y : array
    	(Nf',) log10(S_gw + C).
    max_std : numpy.ndarray or None
    	(8 + Nf',) widest allowed standard deviation of each coordinate; None uses each hyperprior's
    	1-99% half-range for theta and 1 dex for y. (Default: None)

    Returns
    ------------------------------
    cov : numpy.ndarray
    	(8 + Nf', 8 + Nf') joint covariance.
    cov_theta : numpy.ndarray
    	(8, 8) covariance of theta given y, the inverse of -H's theta block (regularized).
    cov_y : numpy.ndarray
    	(Nf', Nf') covariance of y given theta, the inverse of -H's y block (regularized).

    '''
    if max_std is None:
        half = np.array([np.diff(fd.HYPERPRIOR[n].ppf([0.01, 0.99]))[0]/2 for n in fd.CONTEXT_NAMES])
        max_std = np.concatenate([half, np.ones(post.data.fs.size)])
    max_std = np.asarray(max_std, dtype=np.float64)
    P = -post.hessian(theta, y)
    return (_regularized_inverse(P, max_std), _regularized_inverse(P[:8, :8], max_std[:8]),
            _regularized_inverse(P[8:, 8:], max_std[8:]))


def _regularized_inverse(P, cap):
    '''

    Covariance from a precision matrix P (e.g. -H) that need not be positive definite, no wider than
    cap in any coordinate: P is scaled by the caps, its eigenvalues there floored at 1, and inverted.

    Arguments
    ------------------------------
    P : numpy.ndarray
    	(n, n) precision (symmetrized here).
    cap : numpy.ndarray
    	(n,) widest allowed standard deviation of each coordinate.

    Returns
    ------------------------------
    cov : numpy.ndarray
    	(n, n) positive-definite covariance.

    '''
    ## in units of each coordinate's cap a covariance eigenvalue <= 1 keeps every marginal std <= its cap
    Q = cap[:, None]*((P + P.T)/2)*cap[None, :]
    w, V = np.linalg.eigh(Q)
    return cap[:, None]*((V/np.maximum(w, 1.0)) @ V.T)*cap[None, :]


def spectrum_summary(S, truth_S, s_cut=0.0):
    '''

    Summary of an S_gw posterior against the truth, in S_gw (zero-foreground bins included). With a cutoff
    S_cut ('offset-cutoff' emulators) the posterior S_gw is exactly 0 or above S_cut, so true S_gw <= S_cut
    counts as a zero-foreground bin and is compared as 0.

    Arguments
    ------------------------------
    S : numpy.ndarray
    	(n, Nf') S_gw samples, >= 0.
    truth_S : numpy.ndarray
    	(Nf',) true S_gw, >= 0.
    s_cut : float
    	S_cut [1/Hz] = cutoff_frac*C of the emulator; 0 for 'offset'. (Default: 0.0)

    Returns
    ------------------------------
    summary : dict
    	'truth_in_90_fraction': fraction of bins whose central 90% interval holds the truth (true S_gw <= S_cut
    	as 0); 'zero_truth_bins': number of bins with true S_gw <= S_cut (= 0 for 'offset');
    	'p_zero_at_zero_truth': mean posterior P(S_gw = 0) = P(S_gw <= S_cut) over those bins (NaN if none);
    	'p_zero_max_at_nonzero_truth': the largest P(S_gw = 0) over the other bins.

    '''
    S, truth_S = np.asarray(S), np.asarray(truth_S)
    lo, hi = np.percentile(S, [5, 95], axis=0)
    p0 = np.mean(S == 0, axis=0)
    zt = truth_S <= s_cut
    truth_S = np.where(zt, 0.0, truth_S)
    return dict(truth_in_90_fraction=float(np.mean((lo <= truth_S) & (truth_S <= hi))), zero_truth_bins=int(zt.sum()),
                p_zero_at_zero_truth=float(p0[zt].mean()) if zt.any() else float('nan'),
                p_zero_max_at_nonzero_truth=float(p0[~zt].max()) if (~zt).any() else float('nan'))
