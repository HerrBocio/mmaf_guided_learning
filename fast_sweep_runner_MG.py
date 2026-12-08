"""
fast_sweep_runner: runs the (width, depth, prior) hyperparameter sweep in
parallel across GPUsUsage:
    python fast_sweep_runner.py --dry-run                     # show assignment
    python fast_sweep_runner.py --sweep --gpus 0,1,2,3 \
        --grib /path/to/piecewise_detrended.grib \
        --widths 10,30,10,100 --depths 2,2,5,2 \
        --priors 5,10,15,20,25,30,35,40,45,50 \
        --epochs 120 --out-dir ./out
"""

import json
import os
import subprocess
import sys
import time
from utils import login,_csv_ints,_csv_floats,get_parser

from pathlib import Path

import jax

# ----------------------------------------------------------------------------
# sweep construction and partitioning (pure, testable)
# ----------------------------------------------------------------------------

def build_sweep(widths, depths, priors,eps=[3],p_list=[1]):
   assert len(widths) == len(depths), "widths and depths must pair up"
    return [{"width": w, "depth": d, "prior": pi, 'p': h_p, 'eps': ep}
            for w, d in zip(widths, depths) for pi in priors for ep in eps for h_p in p_list]


def partition(items, D):
    return [items[g::D] for g in range(D)]


# ----------------------------------------------------------------------------
# worker: one config end-to-end on selected GPU
# ----------------------------------------------------------------------------

def run_one(cfg, F, args):
    """Full pipeline for one config.  F is the resident field, already on this
    GPU, shared across all of worker's configs."""
    import jax
    import jax.numpy as jnp
    from fastembedding_drop import FastEmbedding
    from fasttrainer_jitted_lr import FastTrainer
    from fastforecast_lr import forecast, forecast_grids, evaluate, save_forecast
    from fasteval_lr import save_model
    
    emb = FastEmbedding(args.a, cfg['p'], args.c, args.dropout,
                        args.x1_lim, args.x2_lim, args.m,
                        args.val, args.horizon, t_size=F.shape[0])
    tr = FastTrainer(emb, cfg["width"], cfg["depth"],
                     lr=args.lr, eps=cfg['eps'], delta=args.delta,
                     prior_var=cfg["prior"],
                     num_prior_draws=args.num_prior_draws,checkpoint=args.cp
                     ,rank=args.rank)

   

    t0 = time.time()
    out = tr.fit(F, args.epochs, seed=args.seed, verbose=False,stream=args.stream)
    t1 = time.time()
    flag = (jnp.sum(jnp.isnan(out['best_params'])) < 1).astype(jnp.int8)
    print('nan count: ', flag) if flag else None
    mean, std, Y = forecast(tr, out["best_params"], F,
                           args.draws, jax.random.PRNGKey(args.seed))
    g_mean, g_std = forecast_grids(mean, std, emb, args.x1_lim, args.x2_lim)
    metrics = evaluate(mean, Y, args.slope, args.quota)

    name = f"{args.name}_w{cfg['width']}_d{cfg['depth']}_pi{cfg['prior']}_p{cfg['p']}_eps{cfg['eps']}_m{args.m}_{args.dim}D.npz"
    path = os.path.join(args.out_dir,name)
    jax.debug.print(f"{g_mean.shape}, {path}, {out['best_params'].shape}")
    #save_forecast(path, g_mean, g_std, emb, metrics, args.slope, args.quota,tr)
    save_model(path,tr,out)
    return {"config": cfg, "file": path,
            "train_seconds": t1 - t0, "best_epoch": out["best_epoch"],
            "final_err": out["history"]["err"][-1],
            "mae_first": float(metrics["mae"][0]),
            "mae_last": float(metrics["mae"][-1])}


def worker_main(args):
    if not args.grib:
        sys.exit("[worker] --grib is required in worker mode")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp
    from fastembedding_drop import load_field

    print(f"[worker gpu {args.gpu}] devices: {jax.devices()}")
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    F = load_field(args.grib, args.x1_lim, args.x2_lim)
    assert (F.shape[1] >1) + (F.shape[-1]>1) == args.dim - 1 , " INCOMPATIBLE DIMS"
    print(f"[worker gpu {args.gpu}] field loaded: {F.shape} "
          f"({time.time() - t0:.1f}s)")

    configs = json.loads(args.configs_json)
    results, failures = [], []
    for i, cfg in enumerate(configs):
        tag = f"w{cfg['width']}_d{cfg['depth']}_pi{cfg['prior']}_p{cfg['p']}_eps{cfg['eps']}"
        print(f"[worker gpu {args.gpu}] ({i + 1}/{len(configs)}) {tag}")
        t = time.time()
        try:
            r = run_one(cfg, F, args)
            results.append(r)
            print(f"[worker gpu {args.gpu}]   done {tag}: "
                  f"{r['train_seconds']:.0f}s train, "
                  f"err {r['final_err']:.4f}, MAE {r['mae_first']:.3f}.."
                  f"{r['mae_last']:.3f} -> {r['file']}")
        except Exception as e:  # noqa: BLE001 - a bad config must not kill the sweep
            failures.append((tag, repr(e)))
            print(f"[worker gpu {args.gpu}]   FAILED {tag}: {e!r}")
        print(f"[worker gpu {args.gpu}]   elapsed {time.time() - t:.0f}s")
    with open(os.path.join(args.out_dir, f"worker_{args.gpu}.json"), "w") as f:
        json.dump({"gpu": args.gpu, "results": results, "failures": failures}, f,
                  indent=1)
    print(f"[worker gpu {args.gpu}] finished: "
          f"{len(results)} ok, {len(failures)} failed")


# ----------------------------------------------------------------------------
# launcher
# ----------------------------------------------------------------------------

def launch(args):
    sweep = build_sweep(args.widths, args.depths, args.priors,args.eps,args.p)
    parts = partition(sweep, len(args.gpus))
    print(f"sweep: {len(sweep)} configs on {len(args.gpus)} GPUs "
          f"({[len(p) for p in parts]} each)")
    if args.dry_run:
        for g, part in zip(args.gpus, parts):
            names = [f"w{c['width']}d{c['depth']}p{c['prior']}" for c in part]
            print(f"  gpu {g}: {names}")
        return parts

    script = os.path.abspath(__file__)
    procs = []
    print(args)
    for g, part in zip(args.gpus, parts):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        print(env["CUDA_VISIBLE_DEVICES"])
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        cmd = [sys.executable, script, "--worker", "--gpu", str(g),
               "--configs-json", json.dumps(part)]
        for key in ("grib", "x1_lim", "x2_lim", "val", "m", "horizon", "a", "c",
                    "dropout", "epochs", "lr", "delta", "draws",
                    "num_prior_draws", "out_dir", "name", "slope", "quota", "seed","stream","cp","dim"):
            cmd += [f"--{key.replace('_', '-')}", str(getattr(args, key))]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [proc.wait() for proc in procs]
    print("worker exit codes:", dict(zip(args.gpus, codes)))
    return codes



def main(argv=None):
    args = get_parser().parse_args(argv)
    if args.worker:
        worker_main(args)
    elif args.sweep or args.dry_run:
        args.gpus = _csv_ints(args.gpus)
        args.widths = _csv_ints(args.widths)
        args.depths = _csv_ints(args.depths)
        args.priors = _csv_ints(args.priors)
        args.p = _csv_ints(args.p)
        args.eps = _csv_floats(args.eps)
        launch(args)
    else:
        get_parser().print_help()


if __name__ == "__main__":
    
    login()
    if '--dry-run' not in sys.argv:
      print('Sweep run')
      main()
    
  
    # ---- self-test of the pure parts ----
    if len(sys.argv) == 1 or "--dry-run" in sys.argv:

        
              
        sweep = build_sweep([10, 30, 10, 1], [2, 2, 5, 2],
                            [5, 10, 15, 20, 25, 30, 35, 40, 45, 50],[])
        assert len(sweep) == 40
        assert sweep[0] == {"width": 10, "depth": 2, "prior": 5,"p": 1}
        assert sweep[1] == {"width": 10, "depth": 2, "prior": 10}
        assert sweep[10] == {"width": 30, "depth": 2, "prior": 5}
        parts = partition(sweep, 4)
        flat = [c for part in parts for c in part]
        assert len(flat) == len(set(map(str, flat))) == 40, "coverage/duplicates"
        assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1
        assert all(len(p) == 10 for p in parts)
        assert parts[0][0] is sweep[0] and parts[1][0] is sweep[1], "round-robin"
        print("fast_sweep_runner self-test: ALL CHECKS PASSED "
              "(40 configs, 4 GPUs, 10 each, round-robin)")
