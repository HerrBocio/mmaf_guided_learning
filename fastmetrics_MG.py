"""
FastMetrics: CRPS / RMSE / ensemble diagnostics for a trained PAC-Bayes
posterior.  Port of metrics.py (Metrics.multi_ef + crps_univ_rank +
rmse_univ_rank) onto the fast framework (fast_embedding / fast_train_step /
fast_forecast); the read.py driver that used them is ported in fast-eval.

USAGE
-----
    ef, Y = posterior_ensemble(tr, params, F, R, jax.random.PRNGKey(0))
    crps = crps_ensemble(ef, Y)          # (n, h)
    mse   = mse_ensemble(ef, Y)          # (n, h)
"""

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from fastembedding_MG import dropout_mask

@partial(jax.jit, static_argnums=(0, 3))
def posterior_ensemble(trainer, params, F, num_draws, key, t_lo=0):
    """Per-point posterior-predictive ensemble on the test cones.
    trainer: FastTrainer; params: (n, 2, dim); F: resident field OR test
    window (t_lo = absolute time of F[0], see fastforecast_MG.test_window);
    num_draws: ensemble size R (static).  Returns (ef, Y): (n, R, h), (n, h),
    horizon axis in emb.test_ends (descending) order.
    """
    emb = trainer.emb
    if getattr(trainer, "sample_k", None):
        key_mask, key_w = jax.random.split(key)
        mask_keys = jax.random.split(key_mask, num_draws)
        masks = jax.vmap(lambda k: emb.sample_offsets(k, trainer.sample_k))(mask_keys)
        h = emb.test_ends.shape[0]
        Y = F[emb.test_ends - t_lo,                        # mask-independent
              emb.r + emb.cs:emb.r + emb.cs + emb.n1,
              emb.r + emb.cs:emb.r + emb.cs + emb.n2]
        Y = jnp.transpose(Y, (1, 2, 0)).reshape(emb.n, h)
        pt = jnp.arange(emb.n)
        c1 = emb.r + emb.cs + pt // emb.n2
        c2 = emb.r + emb.cs + pt % emb.n2
        keys = jax.random.split(key_w, emb.n * num_draws)
        keys = keys.reshape(emb.n, num_draws, 2)              # per point x draw

        def point(p, a1, a2, ks):
            def draw(_, xz):                    # ONE draw (weight + mask) in flight
                k, mask = xz
                dts, dvs, dus = mask[:, 0], mask[:, 1], mask[:, 2]
                idt = emb.test_ends[None, :] - t_lo + dts[:, None]          # (k, m)
                id1 = jnp.broadcast_to((a1 + dvs)[:, None], idt.shape)  # (k, m)
                id2 = jnp.broadcast_to((a2 + dus)[:, None], idt.shape)  # (k, m)
                X = F[idt, id1, id2]                                #  (k, m)
                eps = jax.random.normal(k, (trainer.dim,))
                w = eps * jnp.exp(p[1] / 2.0) + p[0]     # reparameterized posterior
                return _, trainer._forward(X, w)                             # (h,)
            return jax.lax.scan(draw, None, (ks, masks))[1]               # (R, h)
        trainer.emb.masks=masks
        ef = jax.vmap(point)(params, c1, c2, keys)            # (n, R, h)
        return ef, Y
    if getattr(trainer, "dropout_q", None):
        h = emb.test_ends.shape[0]
        batch = emb.batch(F, emb.test_ends, t_lo)              # (n, K+1, h)
        X, Y = batch[:, :-1, :], batch[:, -1, :]
        keys = jax.random.split(key, emb.n * num_draws)
        keys = keys.reshape(emb.n, num_draws, 2)               # per point x draw
        q, fr, bb = trainer.dropout_q, trainer.dropout_frames, trainer.dropout_bits

        def point(p, x, ks):
            def draw(_, k):                     # ONE draw (weight + mask) in flight
                eps = jax.random.normal(k, (trainer.dim,))
                mask = dropout_mask(k, q, trainer.K, h, fr, bb)
                w = eps * jnp.exp(p[1] / 2.0) + p[0]     # reparameterized posterior
                return _, trainer._forward(
                    x * (mask if fr else mask[:, None]), w)     # (h,)
            return jax.lax.scan(draw, None, ks)[1]               # (R, h)

        ef = jax.vmap(point)(params, X, keys)                  # (n, R, h)
        return ef, Y
    batch = trainer.emb.batch(F, trainer.emb.test_ends, t_lo)     # (n, K+1, h)
    X, Y = batch[:, :-1, :], batch[:, -1, :]
    keys = jax.random.split(key, trainer.emb.n * num_draws)
    keys = keys.reshape(trainer.emb.n, num_draws, 2)              # per point x draw

    def point(p, x, ks):
        def draw(_, k):                              # ONE draw in flight
            eps = jax.random.normal(k, (trainer.dim,))
            w = eps * jnp.exp(p[1] / 2.0) + p[0]     # reparameterized posterior
            return _, trainer._forward(x, w)         # (h,)
        return jax.lax.scan(draw, None, ks)[1]        # (R, h)

    ef = jax.vmap(point)(params, X, keys)             # (n, R, h)
    return ef, Y


# ----------------------------------------------------------------------------
# CRPS / MSE of the empirical ensemble
# ----------------------------------------------------------------------------

def crps_pairwise(y, x):
    """
    mean_r |x_r - y| - sum_ij |x_i - x_j| / (2 R^2).  x: (R,), y: scalar.
    """
    M = x.shape[0]
    double_sum = jax.vmap(lambda beta: jax.vmap(jnp.abs)(beta - x))
    double_sum = jnp.sum(double_sum(x))
    crps = jnp.sum(jnp.abs(x - y)) / M - double_sum / (2 * M ** 2)
    return crps


def crps_ensemble(ef, Y):
    """
    Per-(point, step) CRPS:
    crps = mean_r |x_r - y| - (1/R^2) sum_i (2i - R - 1) x_(i)
    ef: (n, R, h) ensemble; Y: (n, h) truth  ->  (n, h).
    """
    R = ef.shape[1]
    xs = jnp.sort(ef, axis=1)                                     # ascending draws
    w = (2.0 * jnp.arange(1, R + 1) - R - 1.0) / (R ** 2)         # rank weights
    term1 = jnp.mean(jnp.abs(ef - Y[:, None, :]), axis=1)         # mean |x - y|
    term2 = jnp.einsum("nrh,r->nh", xs, w)
    return term1 - term2


def mse_ensemble(ef, Y):
    """
    Per-(point, step) MSE over the draws:
    mean_r (x_r - y)^2.  ef: (n, R, h); Y: (n, h)  ->  (n, h).
    """
    return jnp.mean((ef - Y[:, None, :]) ** 2, axis=1)

