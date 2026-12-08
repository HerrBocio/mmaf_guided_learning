"""
Fast forecast head:
    load_field -> FastEmbedding -> FastTrainer.fit -> forecast -> grids -> save
Replaces the ensemble_forecast / ffnnV + reshard + remap_ef chain.

USAGE
-----
    F   = load_field(grib_path, x1_lim, x2_lim)          # resident field
    emb = FastEmbedding(a, p, c, dropout, X1, X2, m_batch, val, horizon, t_size=F.shape[0])
    tr  = FastTrainer(emb, width, depth, ...)
    out = tr.fit(F, epochs)
    mean, std, Y = forecast(tr, out['best_params'], F, num_draws=100, key=jax.random.PRNGKey(0))
    g_mean, g_std = forecast_grids(mean, std, emb, X1, X2)      # (h, X1, X2)
    metrics = evaluate(mean, Y, slope, q)                       # per-step MAE/RMSE
    save_forecast('mstou_forecast.npz', g_mean, g_std, emb, metrics, slope, q)
    # streaming (T >> 1): keep F on the host;
    F_win, t_lo = test_window(F_host, emb)
    mean, std, Y = forecast(tr, out['best_params'], F_win, num_draws=100,
                           key=jax.random.PRNGKey(0), t_lo=t_lo)
"""

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp

from fastembedding_MG import preds_to_grid as emb_preds_to_grid, dropout_mask


@partial(jax.jit, static_argnums=(0, 3))
def forecast(trainer, params, F, num_draws, key, t_lo=0):
    """
    Posterior-predictive ensemble over the test horizon.

    trainer: FastTrainer; params: (n, 2, dim); F: the resident (T, X1, X2)
    field with t_lo=0; num_draws: ensemble size (static); key: PRNGKey.  
    Returns (mean, std, Y) with shapes (n, h),
    (n, h), (n, h), horizon axis in emb.test_ends (descending) order.
    """
    emb = trainer.emb
    if getattr(trainer, "sample_k", None):
        key_mask, key_w = jax.random.split(key)
        mask_keys = jax.random.split(key_mask, num_draws)
        masks = jax.vmap(lambda k: emb.sample_offsets(k, trainer.sample_k))(mask_keys)
        h = emb.test_ends.shape[0]
        Y = F[emb.test_ends - t_lo,                       
              emb.r1 + emb.cs1:emb.r1 + emb.cs1 + emb.n1,
              emb.r2 + emb.cs2:emb.r2 + emb.cs2 + emb.n2]
        Y = jnp.transpose(Y, (1, 2, 0)).reshape(emb.n, h)
        pt = jnp.arange(emb.n)
        c1 = emb.r1 + emb.cs1 + pt // emb.n2
        c2 = emb.r2 + emb.cs2 + pt % emb.n2
        keys = jax.random.split(key_w, emb.n * num_draws)
        keys = keys.reshape(emb.n, num_draws, 2)           # one key per point x draw

        def point(p, a1, a2, ks):
            def draw(_, xz):
                k, mask = xz
                dts, dvs, dus = mask[:, 0], mask[:, 1], mask[:, 2]
                idt = emb.test_ends[None, :] - t_lo + dts[:, None]          # (k, h)
                id1 = jnp.broadcast_to((a1 + dvs)[:, None], idt.shape)  # (k, h)
                id2 = jnp.broadcast_to((a2 + dus)[:, None], idt.shape)  # (k, h)
                X = F[idt, id1, id2]                                #  (k, h)
                eps = jax.random.normal(k, (trainer.dim,))
                w = eps * jnp.exp(p[1] / 2.0) + p[0]
                return _, trainer._forward(X, w)                     # (h,)
            preds = jax.lax.scan(draw, None, (ks, masks))[1]          # (R, h)
            return jnp.mean(preds, axis=0), jnp.std(preds, axis=0)   # (h,), (h,)

        mean, std = jax.vmap(point)(params, c1, c2, keys)
        return mean, std, Y
    if getattr(trainer, "dropout_q", None):
        h = emb.test_ends.shape[0]
        batch = emb.batch(F, emb.test_ends, t_lo)              # (n, K+1, h)
        X, Y = batch[:, :-1, :], batch[:, -1, :]
        keys = jax.random.split(key, emb.n * num_draws)
        keys = keys.reshape(emb.n, num_draws, 2)               # per point x draw
        q, fr, bb = trainer.dropout_q, trainer.dropout_frames, trainer.dropout_bits

        def point(p, x, ks):
            def draw(_, k):                    
                eps = jax.random.normal(k, (trainer.dim,))
                mask = dropout_mask(k, q, trainer.K, h, fr, bb)
                w = eps * jnp.exp(p[1] / 2.0) + p[0]     # reparameterized posterior
                preds = trainer._forward(
                    x * (mask if fr else mask[:, None]), w)      # (h,)
                return _, preds
            preds = jax.lax.scan(draw, None, ks)[1]              # (R, h)
            return jnp.mean(preds, axis=0), jnp.std(preds, axis=0)

        mean, std = jax.vmap(point)(params, X, keys)
        return mean, std, Y
    batch = trainer.emb.batch(F, trainer.emb.test_ends, t_lo)  # (n, K+1, h)
    X = batch[:, :-1, :]
    Y = batch[:, -1, :]

    keys = jax.random.split(key, trainer.emb.n * num_draws)
    keys = keys.reshape(trainer.emb.n, num_draws, 2)       # one key per point x draw

    def point(p, x, ks):
        def draw(_, k):
            eps = jax.random.normal(k, (trainer.dim,))
            w = eps * jnp.exp(p[1] / 2.0) + p[0]
            return _, trainer._forward(x, w)                    # (h,)
        preds = jax.lax.scan(draw, None, ks)[1]                 # (R, h)
        return jnp.mean(preds, axis=0), jnp.std(preds, axis=0)  # (h,), (h,)

    mean, std = jax.vmap(point)(params, X, keys)
    return mean, std, Y


def test_window(F, emb):
    """Streaming helper.  Returns (F_win, t_lo) to pass to forecast(..., t_lo=t_lo)."""
    lo, hi = emb.window_bounds(emb.test_ends)
    return jnp.asarray(np.asarray(F)[lo:hi + 1], dtype=jnp.float32), int(lo)


# ----------------------------------------------------------------------------
# gridding, rescaling, metrics, persistence
# ----------------------------------------------------------------------------

def forecast_grids(mean, std, emb, x1_size, x2_size):
    """Per-point (n, h) outputs -> (h, X1, X2) maps with NaN border of width r
    (preds_to_grid handles the trailing horizon axis natively)."""
    g_mean = np.asarray(emb_preds_to_grid(jnp.asarray(mean), emb, x1_size, x2_size))
    g_std = np.asarray(emb_preds_to_grid(jnp.asarray(std), emb, x1_size, x2_size))
    return np.transpose(g_mean, (2, 0, 1)), np.transpose(g_std, (2, 0, 1))


def evaluate(mean, Y, slope=1.0, q=0.0):
    """Per-horizon-step MAE / RMSE in PHYSICAL units (un-rescales first).
    mean, Y: (n, h) in rescaled units; returns dict of arrays of length h."""
    pm = np.asarray(rescaling_inv(jnp.asarray(mean), slope, q), dtype=np.float64)
    ym = np.asarray(rescaling_inv(jnp.asarray(Y), slope, q), dtype=np.float64)
    err = pm - ym
    return {
        "mae": np.mean(np.abs(err), axis=0),
        "rmse": np.sqrt(np.mean(err ** 2, axis=0)),
        "bias": np.mean(err, axis=0),
    }


def save_forecast(path, g_mean, g_std, emb, metrics, slope, q, trainer=None):
    """
    Writes one .npz with:
    grids (descending horizon order), absolute end times, spread, metrics,
    and the geometry/config needed to interpret them.  trainer: pass the
    FastTrainer to store the MODEL input size.
    """
    fields = dict(
        mean=np.asarray(g_mean),            # (h, X1, X2)
        std=np.asarray(g_std),               # (h, X1, X2),
        params=np.asarray(trainer['best_params']),
        ends=np.asarray(emb.test_ends),     # (h,) absolute times, DESCENDING
        mae=metrics["mae"], rmse=metrics["rmse"], bias=metrics["bias"],
        a=emb.a, p=emb.p, c=emb.c, K=emb.K, r1=emb.r1, r2=emb.r2,
        n1=emb.n1, n2=emb.n2, m_batch=emb.m_batch,
        val_start_idx=emb.val_start_idx, horizon=emb.horizon,
        slope=float(slope), q=float(q)
    )
    if trainer is not None:
        fields["K"] = trainer.K                # model input size (sample_k if masked)
        if trainer.sample_k is not None:
            fields["sample_k"] = int(trainer.sample_k)
        if trainer.dropout_q is not None:      # cell-dropout config, for the record
            fields["dropout_q"] = float(trainer.dropout_q)
            fields["dropout_frames"] = bool(trainer.dropout_frames)
            fields["dropout_bits"] = int(trainer.dropout_bits)
    np.savez(path, **fields)
    return path
