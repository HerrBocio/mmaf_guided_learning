"""
USAGE
-----
    # once, after training (out = tr.fit(...) or sh.fit(...)):
    save_model('fav_w10d2_p15.npz', tr, out)
    # diagnostics on a test window (full GRIB or a test piece):
    res = evaluate_saved('model.npz', 'dataset.grib',
                         num_draws, a_eval, horizon)   
    print_row(res, width=10, depth=2, prior_var=15)
    save_diagnostics('diag_fav_w10d2.npz', res)
"""

import numpy as np
import jax
import jax.numpy as jnp
import os

from fastembedding_MG import FastEmbedding,dropout_mask
from fasttrainer_jitted_MG import FastTrainer
from fastforecast_MG import forecast_grids, test_window
from fastmetrics_MG import crps_ensemble, mse_ensemble, posterior_ensemble


def save_model(path, trainer, out=None):
    """
    Persist a trained posterior for evaluate_saved.
    out: the dict returned by FastTrainer.fit / FastShardedTrainer.fit (its
    best_params, history and best_epoch are stored.
    """
    emb = trainer.emb
    assert emb.cs1 == 0 and emb.cs2 == 0, "cs != 0: store x1/x2 sizes explicitly"
    params = out["best_params"] if out is not None else trainer.params0
    fields = dict(
        params=np.asarray(params, dtype=np.float32),
        arch=np.asarray(trainer.arch, dtype=np.int64),
        prior_var=float(np.exp(-float(np.asarray(trainer.pi_logvar)[0]))),
        a=emb.a, p=emb.p, c=float(emb.c), dropout=emb.dropout,
        x1=emb.n1 + 2 * emb.r1, x2=emb.n2 + 2 * emb.r2,
        m_batch=emb.m_batch, val=emb.val_start_idx, horizon=emb.horizon,
        Lip=float(trainer.Lip),
        sample_k=(trainer.sample_k if trainer.sample_k is not None else 0),
        dropout_q=(float(trainer.dropout_q)
                   if trainer.dropout_q is not None else 0.0),
        dropout_frames=bool(trainer.dropout_frames),
        dropout_bits=int(trainer.dropout_bits))
    if out is not None:
        for k, v in out["history"].items():
            fields["hist_" + k] = np.asarray(v)
        fields["best_epoch"] = out.get("best_epoch", 0)
    np.savez(path, **fields)
    return path


def load_model(path):
    """Inverse of save_model: arch, geometry config, params, history."""
    m = np.load(path)
    model = {
        "arch": [int(v) for v in m["arch"]],
        "config": dict(a=int(m["a"]), p=int(m["p"]), c=float(m["c"]),
                       dropout=int(m["dropout"]), x1=int(m["x1"]), x2=int(m["x2"]),
                       m_batch=int(m["m_batch"]), val=int(m["val"]),
                       horizon=int(m["horizon"])),
        "params": jnp.asarray(m["params"]),
        "prior_var": float(m["prior_var"]), "Lip": float(m["Lip"]),
        "sample_k": (int(m["sample_k"]) if "sample_k" in m.files else 0),
        "dropout_q": (float(m["dropout_q"]) if "dropout_q" in m.files else 0.0),
        "dropout_frames": (bool(m["dropout_frames"])
                           if "dropout_frames" in m.files else True),
        "dropout_bits": (int(m["dropout_bits"])
                         if "dropout_bits" in m.files else 8),
        "history": {k[5:]: np.asarray(m[k]).tolist()
                    for k in m.files if k.startswith("hist_")},
    }
    if "best_epoch" in m:
        model["best_epoch"] = int(m["best_epoch"])
    return model


# ----------------------------------------------------------------------------
# field loading
# ----------------------------------------------------------------------------

def load_field_window(grib_path, x1_lim, x2_lim, t0, t1, lon0=50):
    """load_field with a global time slice [t0, t1)"""
    import xarray as xr
    ds = xr.open_dataset(grib_path+"_piecewise_detrended.grib")
    da = ds["t2m"].isel(time=slice(t0, t1),
                        latitude=slice(0, (x1_lim>0)*x1_lim + (x1_lim==0)*1),
                        longitude=slice(lon0 -  ((x2_lim>0)*x2_lim + (x2_lim==0)*1) // 2, lon0 + ((x2_lim>0)*x2_lim + (x2_lim==0)*1 +1) // 2))
    F = jnp.asarray(da.values, dtype=jnp.float32)
    ds.close()
    return F


# ----------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------

def evaluate(trainer, params, F, num_draws, key, t_lo=0):
    """Full posterior-ensemble diagnostics on the test cones.  Returns a dict:
      ef (n, R, h), Y (n, h), mean/std (n, h)      ensemble + summaries
      crps (n, h), mse (n, h)                      per point and step
      crps_val, mse_val                            column-0 cone
      crps_val_nearest, mse_val_nearest            nearest cone (min end)
      crps_test_mean, mse_test_mean                means over space and steps
      rmse_test_mean                               mean_i sqrt(mean_t mse)
      ends (h,), emb, arch                         for saving / plotting.
    """
    emb = trainer.emb
    ef, Y = posterior_ensemble(trainer, params, F, num_draws, key, t_lo)
    ef_np, Y_np = np.asarray(ef), np.asarray(Y)
    crps = np.asarray(crps_ensemble(ef, jnp.asarray(Y_np)))
    mse = np.asarray(mse_ensemble(ef, jnp.asarray(Y_np)))
    ends = np.asarray(emb.test_ends)
    nearest = int(np.argmin(ends))                # nearest cone (min end time)
    return {"ef": ef, "Y": Y_np,
            "mean": ef_np.mean(axis=1), "std": ef_np.std(axis=1),
            "crps": crps, "mse": mse, "ends": ends,
            "emb": emb, "arch": trainer.arch,
            "crps_val": float(crps[:, 0].mean()),
            "mse_val": float(mse[:, 0].mean()),
            "crps_val_nearest": float(crps[:, nearest].mean()),
            "mse_val_nearest": float(mse[:, nearest].mean()),
            "crps_test_mean": float(crps.mean()),
            "mse_test_mean": float(mse.mean()),
            "rmse_test_mean": float(np.mean(np.sqrt(mse.mean(axis=1))))}


def evaluate_saved(model_path, grib_path, *, num_draws=50, seed=0,
                   a_eval=None, horizon=None, t0=None, t1=None, lon0=50,gpus=None):
    model = load_model(model_path)
    cfg = model["config"]
    
    a = int(a_eval) if a_eval is not None else cfg["a"]
    h = int(horizon) if horizon is not None else cfg["horizon"]
    t0 = cfg["val"] if t0 is None else int(t0)
    t1 = (t0 + h * a + 1) if t1 is None else int(t1)
    emb = FastEmbedding(a, cfg["p"], cfg["c"], cfg["dropout"], cfg["x1"], cfg["x2"],
                        cfg["m_batch"], cfg["val"] - t0, h,
                        t_size=t1 - t0, train=False)
    tr = FastTrainer(emb, model["arch"][1], len(model["arch"]) - 2,
                     prior_var=model["prior_var"], num_prior_draws=100,
                     sample_k=(model["sample_k"] or None),
                     dropout_q=(model["dropout_q"] or None),
                     dropout_frames=model["dropout_frames"],
                     dropout_bits=model["dropout_bits"])
    F = load_field_window(grib_path, cfg["x1"], cfg["x2"], t0, t1, lon0=lon0)
    F_win, t_lo = test_window(F, emb)
    res = evaluate(tr, model["params"], F_win, num_draws,
                   jax.random.PRNGKey(seed), t_lo)
    res["ends_global"] = res["ends"] + t0
    res["model"] = model
    return res


def print_row(res, width, depth, prior_var,file_=None):
    """prints evaluation metrics in the following order:
    CRPS VAL  MSE VAL  CRPS TEST  MSE TEST (val = the column-0 cone)."""
    
    if file_: print('PRINT ON FILE')
    print(f"& $[{width}^{depth}]$ & $N(0,1/{int(round(prior_var))})$ & "
          f"{res['crps_val']:.8f} & {res['mse_val']:.8f} & "
          f"{res['crps_test_mean']:.8f} & {res['mse_test_mean']:.4f}",file=file_)



def save_diagnostics(path, res):
    emb = res["emb"]
    assert emb.cs1 == 0 and emb.cs2 == 0, "cs != 0: pass x1/x2 sizes explicitly"
    g_mean, g_std = forecast_grids(res["mean"], res["std"], emb,
                                   emb.n1 + 2 * emb.r1, emb.n2 + 2 * emb.r2)
    ends = res.get("ends_global", res["ends"])
    np.savez(path, mean=g_mean, std=g_std, ends=ends,
             crps=res["crps"], mse=res["mse"],
             crps_val=res["crps_val"], mse_val=res["mse_val"],
             crps_val_nearest=res["crps_val_nearest"],
             mse_val_nearest=res["mse_val_nearest"],
             crps_test_mean=res["crps_test_mean"],
             mse_test_mean=res["mse_test_mean"],
             rmse_test_mean=res["rmse_test_mean"],
             a=emb.a, p=emb.p, c=emb.c, K=emb.K, r1=emb.r1, r2=emb.r2,	
             n1=emb.n1, n2=emb.n2, horizon=emb.horizon)
    return path
