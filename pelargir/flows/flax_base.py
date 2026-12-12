"""
Flax NNX flow base for the per-band emulator (flows/zuko_base.py is the zuko base; both share the data
layer in flows/data.py).

Adapted from ATLAS/experimental/flax_flows.py (N. Laal, adapted to Flax by A. W. Criswell): a stack of masked-coupling
rational-quadratic-spline (RQS) layers over a standard-normal base; conditioner MLPs map
[y_masked || c] to the spline parameters, with zero-initialised outputs so an untrained flow is
exactly its base; optax Adam; and pure jax.jit functions that take the model as an argument, so
log densities compose under an outer jit / grad / vmap (the entry point for NUTS is
BandedFlowEmulator.jax_log_prob).

Transforms are as follows: N_res dequantized with U(0,1); log10 of N_res and x = log10(S_gw + C)
per bin (flows.data: C = NOISE_FLOOR; a bin with S_gw <= S_cut = cutoff_frac*C, S_gw = 0 alone in the
'offset' mode, is dequantized into the slab [x_top - slab, x_top], x_top = log10(C + S_cut), uniformly
or as a truncated Gaussian; C = 0 for v2 emulators), and lambda_tot already in the
context; every dimension standardized by (x - median)/half-range. Each data dimension is then
scaled by B/max|z| over the training set, so the training data fill [-B, B]; the splines act on
[-B-1, B+1] and are the identity outside. log_prob integrates the count dequantization out by
Gauss-Legendre over u (rows with a slab bin: jointly with the slab bins' positions, by scrambled
Sobol points) and includes every transform's Jacobian, so it is the density of (N_res, S_gw) in
physical units, with a point mass P(S_gw <= S_cut) at the slab; log_prob_x is the density of
(N_res, x), the variable inference samples. sample returns S_gw = 10**x - C above x_top, else 0.

Training keeps each band's best-validation weights (the validation set holds out whole hyperprior
draws); the last epoch's are saved beside them.
"""
import json
import math
import time
import logging
import os
from functools import partial
from typing import NamedTuple

import numpy as np

from .. import backend

jax = backend.import_jax()
import jax.numpy as jnp
from jax import lax
import distrax
import optax
from flax import nnx

from ..log_utils import progress_bar, format_seconds

from .data import (CONTEXT_NAMES, FrequencyBand, make_bands, band_view, _standardizer, gauss_legendre_01,
                   split_by_draw, context_draws, sobol_01, slab_top, in_slab, NOISE_FLOOR, SLAB_DEX, CUTOFF_FRAC,
                   SLAB_SHAPES, QMC_POINTS)

_LN10 = math.log(10.0)
logger = logging.getLogger('pelargir')
_FORMAT = "pelargir-flax-nnx-v4"
## v3 saves (no cutoff) load as the 'offset' mode with a uniform slab; v2 saves (log10 S_gw, no floor) as
## floor = slab = 0
_FORMATS_LOADABLE = (_FORMAT, "pelargir-flax-nnx-v3", "pelargir-flax-nnx-v2")
DTYPES = {'float32': jnp.float32, 'float64': jnp.float64}
## flow evaluations per call of the scrambled-Sobol density (points x rows), so rows with slab bins go through in
## fixed-size chunks that fit an 8 GB GPU
QMC_EVALS_PER_CALL = 2**16


# =============================================================================
# Transforms (pure functions of fitted constants)
# =============================================================================

class BandTransform(NamedTuple):
    '''Fitted data transform of one band: y = (log10 x - loc)/scale*spline_scale, x = (N_deq, S + floor...).'''
    loc: object           ## (1+nf,) medians of log10 x
    scale: object         ## (1+nf,) half-ranges of log10 x
    spline_scale: object  ## (1+nf,) B/max|z|, so the training data fill [-B, B]
    ## the scalar fields below are Python floats (fit_band_transform, load)
    floor: object = 0.0   ## C [1/Hz] of log10(S_gw + C); 0 for v2 emulators (x = log10 S_gw)
    slab: object = 0.0    ## width [dex] of the slab below x_top that S_gw <= S_cut is dequantized into
    cutoff_frac: object = 0.0  ## S_cut/C; 0 is the 'offset' mode (and every save before v4)
    truncnorm: object = 0.0    ## slab shape: 0 uniform, 1 truncated Gaussian (numeric: the transform is a jit pytree)


class ContextTransform(NamedTuple):
    '''Fitted context standardization (c - loc)/scale.'''
    loc: object
    scale: object


## Phi(-3): the truncated-Gaussian slab keeps the central 1 - 2 TN_TAIL of a Gaussian (+-3 sigma)
TN_TAIL = 0.0013498980316300946


def _slab_x(t, v, uniform=False):
    '''

    Slab position x and log|dx/dv| from a dequantization coordinate v in [0, 1): v = 0 is the slab top
    x_top = log10(C + S_cut), v -> 1 its bottom x_top - slab. Uniform: x = x_top - slab v. Truncated
    Gaussian (t.truncnorm = 1): x = x_top - slab/2 - (slab/6) z, z = Phi^-1(a + v (1 - 2a)), a = Phi(-3),
    i.e. a Gaussian centred mid-slab with sigma = slab/6 cut at the slab edges (as ng20astromethods'
    slab_positions). Either way, integrating the flow density in x over the slab is the integral over v
    with the weight |dx/dv|.

    Arguments
    ------------------------------
    t : BandTransform
    	Fitted transform (floor, slab, cutoff_frac, truncnorm).
    v : array
    	(...,) dequantization coordinates in [0, 1).
    uniform : bool
    	Static: use the uniform map whatever t.truncnorm (integrals over the slab), never forming the truncated
    	Gaussian's arrays. (Default: False)

    Returns
    ------------------------------
    x : jax.Array
    	(...,) slab positions log10(S_gw + C).
    log_dxdv : jax.Array
    	(...,) log|dx/dv|.

    '''
    v = jnp.asarray(v, jnp.float64)
    top = slab_top(t.floor, t.cutoff_frac, jnp)
    if uniform:
        return top - t.slab*v, jnp.log(t.slab)*jnp.ones_like(v)
    ## the uniform branch is also the truncated Gaussian's argument, kept finite where unused
    z = jax.scipy.special.ndtri(TN_TAIL + v*(1 - 2*TN_TAIL))
    x_tn = top - t.slab/2 - t.slab/6*z
    log_tn = jnp.log(t.slab/6*(1 - 2*TN_TAIL)) + z**2/2 + 0.5*jnp.log(2*jnp.pi)
    tn = t.truncnorm > 0
    return jnp.where(tn, x_tn, top - t.slab*v), jnp.where(tn, log_tn, jnp.log(t.slab)*jnp.ones_like(v))


def fit_band_transform(N, S, rng, B, floor=NOISE_FLOOR, slab=SLAB_DEX, cutoff_frac=CUTOFF_FRAC, slab_shape='uniform'):
    '''

    BandTransform from training counts N (M,) and spectra S (M, nf): N dequantized with rng, and with
    floor > 0, slab bins (S_gw <= S_cut = cutoff_frac*floor) dequantized into the slab below
    x_top = log10(floor + S_cut), before the median/half-range fit.

    Arguments
    ------------------------------
    N : numpy.ndarray
    	(M,) resolved counts of the band.
    S : numpy.ndarray
    	(M, nf) S_gw in the band's bins, >= 0 (> 0 when floor = 0).
    rng : numpy.random.Generator
    	Dequantization draws.
    B : float
    	The fitted data fill [-B, B].
    floor : float
    	C of x = log10(S_gw + C); 0 is the v2 transform, x = log10 S_gw. (Default: NOISE_FLOOR)
    slab : float
    	Width [dex] of the slab. (Default: SLAB_DEX)
    cutoff_frac : float
    	S_cut/C; 0 is the 'offset' mode (only S_gw = 0 in the slab). Recorded as 0 with floor = 0.
    	(Default: CUTOFF_FRAC)
    slab_shape : str
    	'uniform' or 'truncnorm' (flows.data.SLAB_SHAPES). (Default: 'uniform')

    Returns
    ------------------------------
    transform : BandTransform
    	The fitted transform.

    '''
    if slab_shape not in SLAB_SHAPES:
        raise ValueError("slab_shape must be one of {}, got {!r}".format(SLAB_SHAPES, slab_shape))
    if cutoff_frac < 0:
        raise ValueError("cutoff_frac must be >= 0, got {}".format(cutoff_frac))
    ## with C = 0 there is no slab and S_cut = cutoff_frac*C = 0 whatever the fraction: record it as 0
    cutoff_frac = cutoff_frac if floor > 0 else 0.0
    S = np.asarray(S, dtype=np.float64)
    zero = S == 0
    if np.any(S < 0) or (floor <= 0 and zero.any()):
        raise ValueError("S_gw must be positive in every bin with floor = 0 (and non-negative with floor > 0); "
                         "{} of {} values are not".format(int(np.sum(S < 0) + (floor <= 0)*np.sum(zero)), S.size))
    ## scalar fields stay Python floats (traced as scalars under jit): every device array costs its own allocation,
    ## ~2 MiB each under XLA_PYTHON_CLIENT_ALLOCATOR=platform, which adds up over ~100 bands on an 8 GB GPU
    t = BandTransform(None, None, None, float(floor), float(slab), float(cutoff_frac), float(slab_shape == 'truncnorm'))
    lN = np.log10(np.asarray(N) + rng.uniform(size=len(N)))
    lS = np.log10(S + floor)
    sl = in_slab(S, floor, cutoff_frac)
    if sl.any():
        lS[sl] = np.asarray(_slab_x(t, rng.uniform(size=int(sl.sum())))[0])
    x = np.column_stack([lN, lS])
    med, half = _standardizer(x)
    zmax = np.max(np.abs((x - med)/half), axis=0)
    return t._replace(loc=jnp.asarray(med), scale=jnp.asarray(half),
                      spline_scale=jnp.asarray(B/np.where(zmax > 0, zmax, 1.0)))


def fit_context_transform(context):
    med, half = _standardizer(np.asarray(context, dtype=np.float64))
    return ContextTransform(jnp.asarray(med), jnp.asarray(half))


def band_forward(t, N_deq, S, v=None, uniform_slab=False):
    '''

    The band's flow-space point y and the log Jacobian, from dequantized counts and S_gw.

    Arguments
    ------------------------------
    t : BandTransform
    	Fitted transform.
    N_deq : array
    	(...,) dequantized counts N + u.
    S : array
    	(..., nf) S_gw >= 0 (> S_cut where v is None; > 0 where t.floor = 0).
    v : array or None
    	(..., nf) slab coordinates in [0, 1) (_slab_x) for the slab bins, S_gw <= S_cut (ignored
    	elsewhere); None when there are none. (Default: None)
    uniform_slab : bool
    	Static: map v uniformly over the slab whatever the slab shape (integrals over the slab). (Default: False)

    Returns
    ------------------------------
    y : jax.Array
    	(..., 1+nf) flow-space point.
    logdet : jax.Array
    	(...,) log|dy/dN_deq| + sum over bins above the slab of log|dy/dS| + sum over slab bins of
    	log|dy/dv| (the measure that integrates the flow density over the slab into P(S_gw <= S_cut)).

    '''
    N_deq, S = jnp.asarray(N_deq, jnp.float64), jnp.asarray(S, jnp.float64)
    w = S + t.floor
    if v is None:
        lS = jnp.log10(w)
        ldS = -jnp.log(w*_LN10*t.scale[1:]/t.spline_scale[1:])
    else:
        sl = in_slab(S, t.floor, t.cutoff_frac)
        ## safe branches: log10 of a zero is never formed, so gradients stay finite
        w_safe = jnp.where(sl, 1.0, w)
        x_sl, ldv = _slab_x(t, v, uniform_slab)
        lS = jnp.where(sl, x_sl, jnp.log10(w_safe))
        ldS = jnp.where(sl, ldv + jnp.log(t.spline_scale[1:]/t.scale[1:]),
                        -jnp.log(w_safe*_LN10*t.scale[1:]/t.spline_scale[1:]))
    lx = jnp.concatenate([jnp.log10(N_deq)[..., None], lS], axis=-1)
    y = (lx - t.loc)/t.scale*t.spline_scale
    logdet = -jnp.log(N_deq*_LN10*t.scale[0]/t.spline_scale[0]) + jnp.sum(ldS, axis=-1)
    return y, logdet


def band_forward_x(t, N_deq, x):
    '''

    The band's flow-space point from dequantized counts and the flows' variable x = log10(S_gw + C)
    directly (the inference latent): an affine map in x.

    Arguments
    ------------------------------
    t : BandTransform
    	Fitted transform.
    N_deq : array
    	(...,) dequantized counts N + u.
    x : array
    	(..., nf) log10(S_gw + C).

    Returns
    ------------------------------
    y : jax.Array
    	(..., 1+nf) flow-space point.
    logdet : jax.Array
    	(...,) log|dy/dN_deq| + sum of log|dy/dx| (constant in x).

    '''
    N_deq = jnp.asarray(N_deq, jnp.float64)
    lx = jnp.concatenate([jnp.log10(N_deq)[..., None], jnp.asarray(x, jnp.float64)], axis=-1)
    y = (lx - t.loc)/t.scale*t.spline_scale
    logdet = -jnp.log(N_deq*_LN10*t.scale[0]/t.spline_scale[0]) + jnp.sum(jnp.log(t.spline_scale[1:]/t.scale[1:]))
    return y, logdet


def band_inverse(t, y):
    '''(N_res, S_gw) from y; N_res is the floor of the dequantized count, S_gw = 10**x - C above the slab top
    x_top = log10(C + S_cut) and 0 at or below it (flows.data.unshift).'''
    x = 10**(jnp.asarray(y, jnp.float64)/t.spline_scale*t.scale + t.loc)
    S = x[..., 1:]
    return jnp.floor(x[..., 0]), jnp.where(S > t.floor*(1 + t.cutoff_frac), S - t.floor, 0.0)


def context_forward(ct, context):
    return (jnp.asarray(context, jnp.float64) - ct.loc)/ct.scale


# =============================================================================
# NNX modules (from ATLAS flax_flows.py)
# =============================================================================

class _Conditioner(nnx.Module):
    '''
    MLP mapping [y_masked || c] to RQS parameters of shape (..., D, 3K+1). Every hidden layer is
    ReLU-activated, including the last; the output layer is zero-initialised, so each spline starts
    as the identity.
    '''

    def __init__(self, in_features, D, hidden_sizes, num_params, dtype, *, rngs):
        sizes = [in_features, *hidden_sizes]
        self.hidden = nnx.List([nnx.Linear(a, b, dtype=dtype, param_dtype=dtype, rngs=rngs)
                                for a, b in zip(sizes[:-1], sizes[1:])])
        self.out = nnx.Linear(sizes[-1], D*num_params, kernel_init=nnx.initializers.zeros_init(),
                              bias_init=nnx.initializers.zeros_init(), dtype=dtype, param_dtype=dtype, rngs=rngs)
        self.D = D
        self.num_params = num_params

    def __call__(self, y_masked, c):
        h = jnp.concatenate([y_masked, c], axis=-1)
        for layer in self.hidden:
            h = jax.nn.relu(layer(h))
        return self.out(h).reshape(h.shape[:-1] + (self.D, self.num_params))


class _CouplingRQSFlow(nnx.Module):
    '''
    Masked-coupling RQS layers over N(0, I). Layer i transforms the features where the alternating
    arange(D) % 2 mask is False, with spline parameters from the others and the context. The chain
    is wrapped in Inverse, so log_prob runs data -> latent and forward runs latent -> data.
    '''

    def __init__(self, D, C, num_layers, hidden_sizes, num_bins, B, dtype, *, rngs):
        self.D = int(D)
        self.C = int(C)
        self.num_bins = int(num_bins)
        ## a Python float: RationalQuadraticSpline checks range_min < range_max at construction
        self.B = float(B)
        self.dtype = dtype
        num_params = 3*self.num_bins + 1
        self.conditioners = nnx.List([_Conditioner(self.D + self.C, self.D, hidden_sizes, num_params, dtype, rngs=rngs)
                                      for _ in range(num_layers)])

    def _bijector(self, c):
        B = self.B

        def bijector_fn(params):
            return distrax.RationalQuadraticSpline(params, range_min=-B - 1, range_max=B + 1)

        mask = (jnp.arange(self.D) % 2).astype(bool)
        layers = []
        for conditioner in self.conditioners:
            layers.append(distrax.MaskedCoupling(mask=mask, bijector=bijector_fn,
                                                 conditioner=partial(conditioner, c=c)))
            mask = jnp.logical_not(mask)
        return distrax.Inverse(distrax.Chain(layers))

    def log_prob(self, y, c):
        base = distrax.Independent(distrax.Normal(jnp.zeros(self.D, self.dtype), jnp.ones(self.D, self.dtype)),
                                   reinterpreted_batch_ndims=1)
        return distrax.Transformed(base, self._bijector(c)).log_prob(y)

    def forward(self, z, c):
        return self._bijector(c).forward(z)


# =============================================================================
# Pure jitted functions (the model is an argument, never a closed-over constant)
# =============================================================================

@partial(jax.jit, static_argnames=('n_quad',))
def _log_prob_band(model, t, ct, context, N, S, n_quad):
    '''
    log P(N_res = N, S_gw = S | context), shape (M,): log int_0^1 q(N + u, S | c) du by
    Gauss-Legendre over u, with the transform Jacobian. Transforms run in float64, the flow in its dtype.
    '''
    u, logw = gauss_legendre_01(n_quad)
    c = context_forward(ct, context).astype(model.dtype)
    N = jnp.asarray(N, jnp.float64)
    K, M = n_quad, N.shape[0]
    y, logdet = band_forward(t, N[None, :] + jnp.asarray(u)[:, None], jnp.broadcast_to(S, (K,) + S.shape))
    lq = model.log_prob(y.astype(model.dtype).reshape(K*M, -1), jnp.broadcast_to(c, (K,) + c.shape).reshape(K*M, -1))
    lq = lq.astype(jnp.float64).reshape(K, M) + logdet + jnp.asarray(logw)[:, None]
    return jax.scipy.special.logsumexp(lq, axis=0)


@jax.jit
def _log_prob_band_qmc(model, t, ct, context, N, S, pts):
    '''
    log P(N_res = N, S_gw = S | context), shape (M,), for rows with slab bins (S_gw <= S_cut): the
    integral over the count dequantization u and those bins' slab coordinates v, by the K points
    pts = (u, v...) (K, 1+nf) in [0, 1), v mapped uniformly over the slab. Bins with S_gw > S_cut use their exact
    transform.
    '''
    c = context_forward(ct, context).astype(model.dtype)
    N = jnp.asarray(N, jnp.float64)
    K, M = pts.shape[0], N.shape[0]
    ## the slab mass is the same whatever the map from v to the slab, so integrate with the uniform one: its
    ## weight |dx/dv| = slab is flat, while the truncated Gaussian's grows ~90x at the slab edges and its
    ## importance weights blow up over several slab bins (the slab shape only sets the training dequantization)
    y, logdet = band_forward(t, N[None, :] + pts[:, :1], jnp.broadcast_to(S, (K,) + S.shape),
                             jnp.broadcast_to(pts[:, None, 1:], (K,) + S.shape), uniform_slab=True)
    lq = model.log_prob(y.astype(model.dtype).reshape(K*M, -1), jnp.broadcast_to(c, (K,) + c.shape).reshape(K*M, -1))
    lq = lq.astype(jnp.float64).reshape(K, M) + logdet
    return jax.scipy.special.logsumexp(lq, axis=0) - jnp.log(K)


@partial(jax.jit, static_argnames=('n_quad',))
def _log_prob_band_x(model, t, ct, context, N, x, n_quad):
    '''
    log density of (N_res = N, x) given context, shape (M,), x = log10(S_gw + C) the inference latent:
    Gauss-Legendre over the count dequantization, the transform affine in x (no S_gw Jacobian).
    '''
    u, logw = gauss_legendre_01(n_quad)
    c = context_forward(ct, context).astype(model.dtype)
    N = jnp.asarray(N, jnp.float64)
    K, M = n_quad, N.shape[0]
    y, logdet = band_forward_x(t, N[None, :] + jnp.asarray(u)[:, None], jnp.broadcast_to(x, (K,) + x.shape))
    lq = model.log_prob(y.astype(model.dtype).reshape(K*M, -1), jnp.broadcast_to(c, (K,) + c.shape).reshape(K*M, -1))
    lq = lq.astype(jnp.float64).reshape(K, M) + logdet + jnp.asarray(logw)[:, None]
    return jax.scipy.special.logsumexp(lq, axis=0)


@jax.jit
def _sample_band(model, t, ct, key, context):
    '''One (N_res, S_gw) draw per context row.'''
    c = context_forward(ct, context).astype(model.dtype)
    z = jax.random.normal(key, (c.shape[0], model.D), dtype=model.dtype)
    return band_inverse(t, model.forward(z, c))


@jax.jit
def _nll(model, y, c):
    return -jnp.mean(model.log_prob(y, c))


@jax.jit
def _train_step(model, optimizer, y, c):
    '''One Adam step on the mean NLL in the flow's space; returns the updated (model, optimizer, loss).'''
    loss, grads = nnx.value_and_grad(lambda m: -jnp.mean(m.log_prob(y, c)))(model)
    optimizer.update(model, grads)
    return model, optimizer, loss


@jax.jit
def _train_epoch(model, optimizer, y, c, order):
    '''
    One epoch of Adam steps as a lax.scan over the batches order (n_batches, batch_size) of rows
    of y and c; returns the updated (model, optimizer) and the per-step losses.
    '''
    def step(carry, idx):
        m, opt = carry
        loss, grads = nnx.value_and_grad(lambda mm: -jnp.mean(mm.log_prob(y[idx], c[idx])))(m)
        opt.update(m, grads)
        return (m, opt), loss
    (model, optimizer), losses = lax.scan(step, (model, optimizer), order)
    return model, optimizer, losses


# =============================================================================
# Band flows and the emulator
# =============================================================================

class BandFlow:
    '''

    One band's flow: a _CouplingRQSFlow over y = BandTransform(N_res + u, S_gw), conditioned on the
    standardized context.

    Arguments
    ------------------------------
    band : flows.data.FrequencyBand
    	The band this flow models.
    n_context : int
    	Context dimension. (Default: len(CONTEXT_NAMES))
    flow_num_layers : int
    	Masked-coupling RQS layers. (Default: 8)
    hidden_size : int
    	Width of each conditioner hidden layer. (Default: 512)
    mlp_num_layers : int
    	Hidden layers per conditioner. (Default: 2)
    num_bins : int
    	Spline bins per layer. (Default: 8)
    B : float
    	The training data fill [-B, B]; splines act on [-B-1, B+1]. (Default: 4.0)
    dtype : str
    	'float64' or 'float32' for the flow (transforms are float64). (Default: 'float64')
    seed : int
    	Parameter initialization seed. (Default: 0)

    Returns
    ------------------------------
    None

    '''

    def __init__(self, band, n_context=len(CONTEXT_NAMES), flow_num_layers=8, hidden_size=512, mlp_num_layers=2,
                 num_bins=8, B=4.0, dtype='float64', seed=0):
        self.band = band
        self.features = 1 + band.nf
        self.n_context = n_context
        self.kwargs = dict(flow_num_layers=flow_num_layers, hidden_size=hidden_size, mlp_num_layers=mlp_num_layers,
                           num_bins=num_bins, B=float(B), dtype=dtype)
        self.model = _CouplingRQSFlow(self.features, n_context, flow_num_layers, [hidden_size]*mlp_num_layers,
                                      num_bins, B, DTYPES[dtype], rngs=nnx.Rngs(params=jax.random.key(seed)))
        self.transform = None
        self.context_transform = None
        ## last-epoch parameters (_flat_params), set by train_band_flow (the model holds the best ones)
        self.final_params = None

    @property
    def dtype(self):
        return self.model.dtype

    def n_params(self):
        return int(sum(np.size(v) for v in jax.tree_util.tree_leaves(nnx.state(self.model, nnx.Param))))

    def fit_transforms(self, context, N, S, rng, floor=NOISE_FLOOR, slab=SLAB_DEX, cutoff_frac=CUTOFF_FRAC,
                       slab_shape='uniform'):
        self.transform = fit_band_transform(N, S, rng, self.kwargs['B'], floor, slab, cutoff_frac, slab_shape)
        self.context_transform = fit_context_transform(context)
        return self

    def log_prob(self, context, N, S, n_quad=32, n_qmc=QMC_POINTS):
        '''

        log P(N, S | context) with a point mass P(S_gw <= S_cut) at the slab (S_gw = 0 in the 'offset'
        mode). Rows with S_gw > S_cut in every bin use Gauss-Legendre over the count dequantization
        (exact, and differentiable in context and S: traced inputs always take this path, so they must be
        above the slab); rows with a slab bin integrate the count and their slab bins' positions jointly
        by n_qmc scrambled Sobol points.

        Arguments
        ------------------------------
        context : array
        	(M, 8) or (1, 8) contexts.
        N : array
        	(M,) resolved counts.
        S : array
        	(M, nf) S_gw >= 0.
        n_quad : int
        	Gauss-Legendre nodes. (Default: 32)
        n_qmc : int
        	Sobol points for rows with slab bins. (Default: QMC_POINTS)

        Returns
        ------------------------------
        log_prob : jax.Array
        	(M,) log density.

        '''
        context, N = jnp.atleast_2d(context), jnp.asarray(N)
        try:
            S_host = np.asarray(S, dtype=np.float64)
        except (TypeError, jax.errors.TracerArrayConversionError):
            S_host = None
        t = self.transform
        zero_rows = None if S_host is None else np.any(in_slab(S_host, float(t.floor), float(t.cutoff_frac)), axis=-1)
        if zero_rows is None or not zero_rows.any():
            return _log_prob_band(self.model, self.transform, self.context_transform, context, N,
                                  jnp.asarray(S, jnp.float64), n_quad)
        if float(self.transform.floor) <= 0:
            raise ValueError("S_gw = 0 in band {}, which this emulator (floor 0, format v2) can't "
                             "represent".format(self.band.index))
        context = np.broadcast_to(np.asarray(context, dtype=np.float64), (S_host.shape[0], context.shape[1]))
        N = np.asarray(N, dtype=np.float64)
        out = np.empty(S_host.shape[0])

        def padded(rows):
            '''(context, N, S) of the given rows, padded with copies of the first to a power of 2, and the row
            count: the split into rows with and without slab bins varies, and each new length would compile anew.'''
            idx = np.flatnonzero(rows)
            idx = np.concatenate([idx, np.repeat(idx[:1], (1 << (idx.size - 1).bit_length()) - idx.size)])
            return jnp.asarray(context[idx]), jnp.asarray(N[idx]), jnp.asarray(S_host[idx]), int(rows.sum())

        pos = ~zero_rows
        if pos.any():
            c_p, N_p, S_p, n = padded(pos)
            out[pos] = np.asarray(_log_prob_band(self.model, self.transform, self.context_transform, c_p, N_p, S_p,
                                                 n_quad))[:n]
        pts = jnp.asarray(sobol_01(n_qmc, 1 + self.band.nf))
        ## rows with slab bins in fixed chunks of a power of 2 (one compile), points x rows within QMC_EVALS_PER_CALL
        chunk = 1 << max(0, int(np.log2(max(QMC_EVALS_PER_CALL//n_qmc, 1))))
        idx = np.flatnonzero(zero_rows)
        vals = []
        for lo in range(0, idx.size, chunk):
            part = idx[lo:lo + chunk]
            ## full-width chunks when there are several; a lone short one only up to a power of 2
            width = chunk if idx.size > chunk else 1 << (part.size - 1).bit_length()
            take = np.concatenate([part, np.repeat(part[:1], width - part.size)])
            vals.append(np.asarray(_log_prob_band_qmc(self.model, self.transform, self.context_transform,
                                                      jnp.asarray(context[take]), jnp.asarray(N[take]),
                                                      jnp.asarray(S_host[take]), pts))[:part.size])
        out[zero_rows] = np.concatenate(vals)
        return jnp.asarray(out)

    def log_prob_x(self, context, N, x, n_quad=32):
        '''log density of (N, x = log10(S_gw + C)) given context, shape (M,), as a JAX array.'''
        return _log_prob_band_x(self.model, self.transform, self.context_transform, jnp.atleast_2d(context),
                                jnp.asarray(N), jnp.asarray(x, jnp.float64), n_quad)

    def sample(self, context, key):
        return _sample_band(self.model, self.transform, self.context_transform, key, jnp.atleast_2d(context))

    def config(self):
        return dict(band=self.band.to_dict(), features=self.features, **self.kwargs)

    def arch(self):
        '''

        The resolved architecture: the constructor arguments other than band and seed, as saved with an emulator.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        arch : dict
        	n_context, flow_num_layers, hidden_size, mlp_num_layers, num_bins, B and dtype.

        '''
        return dict(n_context=self.n_context, **self.kwargs)


def train_band_flow(flow, context, N, S, n_epochs=500, batch_size=4096, lr=1e-4, val_frac=0.1, seed=0, progress=True,
                    draws=None, floor=NOISE_FLOOR, cutoff_frac=CUTOFF_FRAC, slab_shape='uniform'):
    '''

    Fit flow's transforms and train it by maximum likelihood in the flow's space, re-dequantizing N
    every epoch (as flows.train_band_flow). Each epoch is one jitted lax.scan over its batches; the
    last partial batch is dropped, so every batch has one shape (with fewer rows than batch_size,
    each epoch is one batch of all of them). The validation set holds out whole hyperprior draws
    (flows.data.split_by_draw) with a fixed dequantization; the parameters with the lowest validation
    loss are restored at the end, and the last epoch's are kept in flow.final_params.

    Arguments
    ------------------------------
    flow : BandFlow
    	Flow to train.
    context : numpy.ndarray
    	(M, C) context rows.
    N : numpy.ndarray
    	(M,) resolved counts of the band.
    S : numpy.ndarray
    	(M, nf) foreground PSD in the band's bins.
    n_epochs : int
    	Training epochs. (Default: 500)
    batch_size : int
    	Rows per Adam step. (Default: 4096)
    lr : float
    	Adam learning rate. (Default: 1e-4)
    val_frac : float
    	Fraction of the draws held out for validation. (Default: 0.1)
    seed : int
    	Seed of the split, dequantization and batch order. (Default: 0)
    progress : bool
    	Show an epoch progress bar and log the result (each epoch at DEBUG). (Default: True)
    draws : numpy.ndarray or None
    	(M,) hyperprior draw of each row; None treats rows with equal contexts as one draw. (Default: None)
    floor : float
    	C of x = log10(S_gw + C); bins with S_gw <= S_cut are dequantized into the slab below
    	x_top = log10(C + S_cut), afresh each epoch (fixed for the validation set). 0 is the v2 transform,
    	log10 S_gw. (Default: NOISE_FLOOR)
    cutoff_frac : float
    	S_cut/C: 0 is the 'offset' mode (only S_gw = 0 in the slab), > 0 'offset-cutoff'. (Default: CUTOFF_FRAC)
    slab_shape : str
    	'uniform' or 'truncnorm' slab dequantization (flows.data.SLAB_SHAPES). (Default: 'uniform')

    Returns
    ------------------------------
    history : dict
    	Per-epoch 'train' and 'val' losses, 'best_epoch' and 'best_val' (NaN val losses without a validation set).

    '''
    rng = np.random.default_rng(seed)
    val, trn = split_by_draw(context_draws(context) if draws is None else draws, val_frac, rng)
    n_val = val.size
    flow.fit_transforms(context[trn], N[trn], S[trn], rng, floor=floor, cutoff_frac=cutoff_frac, slab_shape=slab_shape)
    dt = flow.dtype

    c_all = context_forward(flow.context_transform, context).astype(dt)
    N_all, S_all = jnp.asarray(N, jnp.float64), jnp.asarray(S, jnp.float64)
    ## slab coordinates for the slab bins (drawn only when there are any, so slab-free training is unchanged)
    has_zero = bool(np.any(in_slab(np.asarray(S), floor, cutoff_frac)))
    slab_v = lambda n: jnp.asarray(rng.uniform(size=(n, flow.band.nf))) if has_zero else None
    ## fixed dequantization for the validation loss, so it is comparable across epochs
    y_val = band_forward(flow.transform, N_all[val] + jnp.asarray(rng.uniform(size=n_val)), S_all[val],
                         slab_v(n_val))[0].astype(dt)
    c_val, c_trn = c_all[val], c_all[trn]

    model = flow.model
    optimizer = nnx.Optimizer(model, optax.adam(lr), wrt=nnx.Param)
    history = dict(train=[], val=[])
    ## fewer rows than one batch: train on all of them each step
    batch_size = min(batch_size, len(trn))
    n_batches = len(trn)//batch_size
    ## host copies of the parameters (a few tens of MB), taken only when the validation loss improves
    snapshot = lambda: {k: np.array(v) for k, v in _flat_params(model).items()}
    best, best_epoch, best_val = None, None, np.inf
    t0 = time.time()
    bar = progress_bar(range(n_epochs), desc=f"band {flow.band.index}", unit='epoch', enabled=progress, leave=False)
    for epoch in bar:
        u = jnp.asarray(rng.uniform(size=len(trn)))
        y_trn = band_forward(flow.transform, N_all[trn] + u, S_all[trn], slab_v(len(trn)))[0].astype(dt)
        order = jnp.asarray(rng.permutation(len(trn))[:n_batches*batch_size].reshape(n_batches, batch_size))
        model, optimizer, losses = _train_epoch(model, optimizer, y_trn, c_trn, order)
        history['train'].append(float(jnp.mean(losses)))
        v = float(_nll(model, y_val, c_val)) if n_val else float('nan')
        history['val'].append(v)
        ## NaN never compares lower, so without a validation set no epoch is "best"
        if v < best_val:
            best, best_epoch, best_val = snapshot(), epoch, v
        if progress:
            bar.set_postfix(train=f"{history['train'][-1]:.4f}", val=f"{v:.4f}", best=f"{best_val:.4f}", refresh=False)
            logger.debug("band %d epoch %d: train %.4f, val %.4f (best %.4f)", flow.band.index, epoch,
                         history['train'][-1], v, best_val)
    flow.final_params = snapshot()
    if best is None:
        best_epoch, best_val = n_epochs - 1, float('nan')
    else:
        _set_params(model, best, 'the best-validation checkpoint')
    flow.model = model
    history.update(best_epoch=int(best_epoch), best_val=float(best_val))
    if progress:
        logger.info("band %d: %d epochs on %d rows in %s; best val %.4f at epoch %d", flow.band.index, n_epochs,
                    len(trn), format_seconds(time.time() - t0), best_val, best_epoch)
    return history


class BandedFlowEmulator:
    '''

    One BandFlow per band; the population-conditional density of (N_res per band, S_gw per bin)
    is the product over bands. Same interface as zuko_base.BandedFlowEmulator, plus jax_log_prob
    (S_gw > 0) and jax_log_prob_x (in x = log10(S_gw + C), the inference latent).

    Arguments
    ------------------------------
    bands : list of flows.data.FrequencyBand
    	Bands on fbins[1:].
    fbins : numpy.ndarray
    	(N_bins + 1,) model bin centres.
    seed : int
    	Seed of the flows' initial parameters (band j uses seed + j). (Default: 0)
    n_bins_thresh : int or None
    	Nominal (thresholding) bin count of the training set, heterodyned onto fbins; None for a set
    	thresholded on fbins itself (and emulators saved before heterodyning). (Default: None)
    **flow_kwargs
    	BandFlow arguments (architecture).

    Returns
    ------------------------------
    None

    '''

    def __init__(self, bands, fbins, seed=0, n_bins_thresh=None, **flow_kwargs):
        self.bands = bands
        self.fbins = np.asarray(fbins)
        self.n_bins_thresh = None if n_bins_thresh is None else int(n_bins_thresh)
        self.flow_kwargs = flow_kwargs
        self.seed = seed
        self.flows = [BandFlow(b, seed=seed + j, **flow_kwargs) for j, b in enumerate(bands)]
        self.key = jax.random.key(seed + 12345)

    @property
    def fs(self):
        return self.fbins[1:]

    def n_params(self):
        return [f.n_params() for f in self.flows]

    @property
    def floor(self):
        '''C of x = log10(S_gw + C), shared by every band (0 for v2 emulators, x = log10 S_gw).'''
        floors = {float(f.transform.floor) for f in self.flows}
        if len(floors) != 1:
            raise ValueError("bands have different floors: {}".format(sorted(floors)))
        return floors.pop()

    @property
    def cutoff_frac(self):
        '''S_cut/C, shared by every band: 0 for the 'offset' mode (and every save before v4).'''
        fracs = {float(f.transform.cutoff_frac) for f in self.flows}
        if len(fracs) != 1:
            raise ValueError("bands have different cutoff fractions: {}".format(sorted(fracs)))
        return fracs.pop()

    @property
    def zero_handling(self):
        ''''offset' (only S_gw = 0 in the slab) or 'offset-cutoff' (S_gw <= cutoff_frac*C).'''
        return 'offset-cutoff' if self.cutoff_frac > 0 else 'offset'

    def jax_log_prob(self, context, N_bands, S, n_quad=32):
        '''
        Sum over bands of log P(N_band, S_band | context), shape (M,), as a pure JAX function of
        context (M, 8), N_bands (M, n_bands) and S (M, Nf') with S_gw > S_cut in every bin: usable
        inside jit / grad / vmap (log_prob handles slab values).
        '''
        total = 0.0
        for j, f in enumerate(self.flows):
            total = total + _log_prob_band(f.model, f.transform, f.context_transform, context, N_bands[:, j],
                                           S[:, f.band.slice], n_quad)
        return total

    def jax_log_prob_x(self, context, N_bands, x, n_quad=32):
        '''
        Sum over bands of the log density of (N_band, x_band) given context, shape (M,), x = log10(S_gw + C)
        (M, Nf'): the inference latent's density, a pure JAX function usable inside jit / grad / vmap.
        '''
        total = 0.0
        for j, f in enumerate(self.flows):
            total = total + _log_prob_band_x(f.model, f.transform, f.context_transform, context, N_bands[:, j],
                                             x[:, f.band.slice], n_quad)
        return total

    def _broadcast(self, context, N_bands, S):
        context = np.atleast_2d(np.asarray(context, dtype=np.float64))
        M = context.shape[0]
        N_bands = np.array(np.broadcast_to(np.asarray(N_bands), (M, len(self.bands))), dtype=np.float64)
        S = np.array(np.broadcast_to(np.asarray(S, dtype=np.float64), (M, self.fs.size)))
        return context, N_bands, S

    def log_prob(self, context, N_bands, S, n_quad=32, n_qmc=QMC_POINTS):
        '''
        As zuko_base.BandedFlowEmulator.log_prob, returning numpy: context (M, 8); N_bands (n_bands,)
        or (M, n_bands); S (Nf',) or (M, Nf') on fbins[1:], >= 0 (rows with slab values as BandFlow.log_prob).
        '''
        context, N_bands, S = self._broadcast(context, N_bands, S)
        if not np.any(in_slab(S, self.floor, self.cutoff_frac)):
            return np.asarray(self.jax_log_prob(jnp.asarray(context), jnp.asarray(N_bands), jnp.asarray(S), n_quad))
        return sum(np.asarray(f.log_prob(context, N_bands[:, j], S[:, f.band.slice], n_quad=n_quad, n_qmc=n_qmc))
                   for j, f in enumerate(self.flows))

    def log_prob_x(self, context, N_bands, x, n_quad=32):
        '''log density of (N_res per band, x = log10(S_gw + C)) given context, shape (M,), as numpy.'''
        context, N_bands, x = self._broadcast(context, N_bands, x)
        return np.asarray(self.jax_log_prob_x(jnp.asarray(context), jnp.asarray(N_bands), jnp.asarray(x), n_quad))

    def band_log_prob(self, j, context, N, S, n_quad=32, n_qmc=QMC_POINTS):
        '''log P(N, S | context) for band j alone, shape (M,), as numpy.'''
        return np.asarray(self.flows[j].log_prob(np.atleast_2d(context), N, S, n_quad=n_quad, n_qmc=n_qmc))

    def sample(self, context):
        '''One draw per context row: N_res per band (M, n_bands) and S_gw (M, Nf'), NaN outside the bands.'''
        context = np.atleast_2d(context)
        N = np.zeros((context.shape[0], len(self.bands)))
        S = np.full((context.shape[0], self.fs.size), np.nan)
        for j, f in enumerate(self.flows):
            self.key, k = jax.random.split(self.key)
            Nj, Sj = f.sample(context, k)
            N[:, j] = np.asarray(Nj)
            S[:, f.band.slice] = np.asarray(Sj)
        return N, S

    def save(self, directory):
        '''

        Save the emulator: emulator.json (bands, resolved architecture, fitted transforms),
        emulator.npz (the current, i.e. best-validation, parameters) and, after training,
        emulator_final.npz (last-epoch parameters, same layout).

        Arguments
        ------------------------------
        directory : str
        	Output directory, created if needed.

        Returns
        ------------------------------
        None

        '''
        os.makedirs(directory, exist_ok=True)
        meta = dict(flow_base='flax', format=_FORMAT, fbins=self.fbins.tolist(), n_bins_thresh=self.n_bins_thresh,
                    bands=[b.to_dict() for b in self.bands], flow_kwargs=self.flows[0].arch(), seed=self.seed,
                    context_names=CONTEXT_NAMES,
                    transforms=[{k: np.asarray(v).tolist() for k, v in f.transform._asdict().items()}
                                for f in self.flows],
                    context_transforms=[{k: np.asarray(v).tolist() for k, v in f.context_transform._asdict().items()}
                                        for f in self.flows])
        with open(os.path.join(directory, 'emulator.json'), 'w') as fh:
            json.dump(meta, fh, indent=1)
        band_params = lambda per_band: {'band{}/{}'.format(j, path): v for j, flat in enumerate(per_band)
                                        for path, v in flat.items()}
        np.savez(os.path.join(directory, 'emulator.npz'), **band_params([_flat_params(f.model) for f in self.flows]))
        final_path = os.path.join(directory, 'emulator_final.npz')
        if all(f.final_params is not None for f in self.flows):
            np.savez(final_path, **band_params([f.final_params for f in self.flows]))
        elif os.path.exists(final_path):
            ## never leave final parameters from another emulator beside these
            os.remove(final_path)

    @classmethod
    def load(cls, directory, weights='best'):
        '''

        Load an emulator saved by save().

        Arguments
        ------------------------------
        directory : str
        	Emulator directory.
        weights : str
        	'best' (emulator.npz) or 'final' (emulator_final.npz). (Default: 'best')

        Returns
        ------------------------------
        emulator : BandedFlowEmulator
        	The emulator.

        '''
        with open(os.path.join(directory, 'emulator.json')) as fh:
            meta = json.load(fh)
        if meta.get('format') not in _FORMATS_LOADABLE:
            raise ValueError("{} is not a {} emulator (saved by an older pelargir?); retrain it".format(
                directory, _FORMAT))
        name = {'best': 'emulator.npz', 'final': 'emulator_final.npz'}[weights]
        fbins = np.asarray(meta['fbins'])
        bands = [FrequencyBand(b['index'], b['start'], b['stop'], fbins[1:][b['start']:b['stop']])
                 for b in meta['bands']]
        em = cls(bands, fbins, seed=meta['seed'], n_bins_thresh=meta.get('n_bins_thresh'), **meta['flow_kwargs'])
        data = np.load(os.path.join(directory, name))
        for j, f in enumerate(em.flows):
            ## scalar fields as Python floats, as fit_band_transform
            f.transform = BandTransform(**{k: jnp.asarray(v) if np.ndim(v) else float(v)
                                           for k, v in meta['transforms'][j].items()})
            f.context_transform = ContextTransform(**{k: jnp.asarray(v) for k, v in meta['context_transforms'][j].items()})
            prefix = 'band{}/'.format(j)
            _set_params(f.model, {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix)}, directory)
        return em


def _path_str(path):
    return "/".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in path)


def _flat_params(model):
    '''Parameters keyed by their path in the module tree, as numpy (ATLAS _flat_params).'''
    pure = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    return {_path_str(p): np.asarray(v) for p, v in jax.tree_util.tree_flatten_with_path(pure)[0]}


def _set_params(model, flat, source):
    '''Load flat path-keyed parameters into model, which must have the same architecture.'''
    state = nnx.state(model, nnx.Param)
    pure = nnx.to_pure_dict(state)
    leaves, treedef = jax.tree_util.tree_flatten_with_path(pure)
    want = {_path_str(p): np.shape(v) for p, v in leaves}
    got = {k: np.shape(v) for k, v in flat.items()}
    if want != got:
        differ = sorted(k for k in want.keys() | got.keys() if want.get(k) != got.get(k))
        raise ValueError("{} holds a different architecture; mismatched parameters: {}".format(source, differ[:6]))
    new = [jnp.asarray(flat[_path_str(p)], dtype=np.asarray(v).dtype) for p, v in leaves]
    nnx.replace_by_pure_dict(state, jax.tree_util.tree_unflatten(treedef, new))
    nnx.update(model, state)


def train_emulator(ts, bands=None, flow_kwargs=None, seed=0, **train_kwargs):
    '''

    Train a BandedFlowEmulator on a TrainingSet, one band at a time, on x = log10(S_gw + C) with
    slab bins dequantized (train_band_flow's floor, cutoff_frac and slab_shape); each band's validation
    set holds out whole hyperprior draws (TrainingSet.draw_index).

    Arguments
    ------------------------------
    ts : flows.data.TrainingSet
    	Training set.
    bands : list of flows.data.FrequencyBand or None
    	Bands; None uses make_bands(ts.fs). (Default: None)
    flow_kwargs : dict or None
    	BandFlow arguments (architecture, dtype). (Default: None)
    seed : int
    	Seed of the parameter initialization and of training. (Default: 0)
    **train_kwargs
    	Passed to train_band_flow.

    Returns
    ------------------------------
    emulator : BandedFlowEmulator
    	The trained emulator (best-validation parameters).
    histories : list of dict
    	Per-band train_band_flow histories, plus 'slab_fraction' (the fraction of the band's S_gw values in
    	the slab, S_gw <= S_cut), 'zero_fraction' (the fraction that are 0) and 'cutoff_frac'.

    '''
    bands = make_bands(ts.fs) if bands is None else bands
    em = BandedFlowEmulator(bands, ts.fbins, seed=seed, n_bins_thresh=ts.meta.get('n_bins_thresh'),
                            **(flow_kwargs or {}))
    draws = ts.draw_index
    histories = []
    for f in progress_bar(em.flows, desc='bands', unit='band', enabled=train_kwargs.get('progress', True)):
        context, N, S = band_view(ts, f.band)
        h = train_band_flow(f, context, N, S, seed=seed, draws=draws, **train_kwargs)
        t = f.transform
        h['slab_fraction'] = float(np.mean(in_slab(np.asarray(S), float(t.floor), float(t.cutoff_frac))))
        h['zero_fraction'] = float(np.mean(np.asarray(S) == 0))
        h['cutoff_frac'] = float(t.cutoff_frac)
        histories.append(h)
    return em, histories
