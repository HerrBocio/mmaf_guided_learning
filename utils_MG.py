import argparse
from klog_full import wait_for_afs_token
from pathlib import Path
# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def get_parser():
    pa = argparse.ArgumentParser(description="PAC-Bayes sweep across GPUs")
    mode = pa.add_mutually_exclusive_group()
    mode.add_argument("--sweep", action="store_true", help="launcher mode")
    mode.add_argument("--worker", action="store_true", help="worker mode (spawned)")
    mode.add_argument("--dry-run", action="store_true",
                      help="launcher mode, print assignment only"
                      )
    mode.add_argument("--eval", action="store_true", help="eval mode")
    mode.add_argument('--subplots',action="store_true",help="produces gridded plots")
    pa.add_argument('--raw', type=bool,default=False,help='plots residual vs. original data')
    pa.add_argument("--gpus", type=str, default="0,1,2,3")
    pa.add_argument("--configs-json", type=str, default=None,
                    help="worker: its share of the sweep")
    pa.add_argument("--gpu", type=int, default=0, help="worker: its gpu id (log tag)")
    # sweep definition
    pa.add_argument("--widths", type=str, default="100,30,10,10")
    pa.add_argument("--depths", type=str, default="2,2,5,2")
    pa.add_argument("--priors", type=str,
                    default="5,10,15,20,25,30,35,40,45,50")
    # data / pipeline (defaults mirror the MSTOU config)
    pa.add_argument("--grib", type=str, required=False,
                    default= '/afs/tu-chemnitz.de/project/mmaf_unbounded/amazon/fav1525',
                    help="path to amazon datasets (workers)")
    pa.add_argument("--x1-lim", type=int, default=99)
    pa.add_argument("--x2-lim", type=int, default=99)
    pa.add_argument("--dim", type=int, default=3)
    pa.add_argument("--val", type=int, default=86184)
    pa.add_argument("--rank", type=int, default=0)
    pa.add_argument("--m", type=int, default=500)
    pa.add_argument("--horizon", type=int, default=100)
    pa.add_argument("--a", type=int, default=4)
    pa.add_argument("--c", type=float, default=2.9493)
    pa.add_argument("--p", type=str, default='1')
    pa.add_argument("--dropout", type=int, default=1)
    # training
    pa.add_argument("--epochs", type=int, default=120)
    pa.add_argument("--lr", type=float, default=0.005)
    pa.add_argument("--eps", type=str, default='3.0')
    pa.add_argument("--delta", type=float, default=0.025)
    pa.add_argument("--draws", type=int, default=100)
    pa.add_argument("--num-prior-draws", type=int, default=1000)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--stream", type=bool, default=False)
    pa.add_argument("--cp", type=bool, default=False)
    # output / rescaling
    pa.add_argument("--out-dir", type=str, default="/LOCAL/prol/fast_mmaf/out")
    pa.add_argument("--save-dir", type=str, default="fast_mmaf/out")
    pa.add_argument("--name", type=str, default="MSTOU")
    pa.add_argument("--slope", type=float, default=1.0)
    pa.add_argument("--quota", type=float, default=0.0)
    return pa


def _csv_ints(s):
    return [int(x) for x in s.split(",") if x.strip()]

def _csv_floats(s):
    return [float(x) for x in s.split(",") if x.strip()]



def login():
  PASSWORD_FILE = Path.home() / '.p.gpg'#".afs_password"
  USR_FILE = Path.home() / '.usr.gpg'
  
  NTFY_TOPIC = "afs_auth_prol"
  NTFY_URL = f"https://ntfy.sh/{NTFY_TOPIC}"

  if wait_for_afs_token(PASSWORD_FILE):

    print("AFS token found. Proceeding with simulation...")

    # run_simulation()
  
  else:
  
    print("AFS token not found. Exiting.")
    raise SystemExit(1)

