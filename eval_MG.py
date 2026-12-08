import os
import argparse
import numpy as np
from pathlib import Path
from utils import get_parser,_csv_ints, login


def main(argv=None):
    args = get_parser().parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    if args.eval:
        login()
        args.widths = _csv_ints(args.widths)
        args.depths = _csv_ints(args.depths)
        args.priors = _csv_ints(args.priors)
        start_eval(args)
    else:
        get_parser().print_help()
    


def start_eval(args):
  with open(f'eval_mathgeo_{args.name}_m{args.m}_{args.dim}D.txt','w') as file_:
    for w,d in zip(args.widths,args.depths):
        for pi in args.priors:
           res=evaluate_saved(args.out_dir+f"/{args.name}_w{w}_d{d}_pi{pi}_p{1}_eps{3.0}_m{args.m}_{args.dim}D.npz",args.grib,gpus=args.gpus)
           print_row(res,w,d,pi,file_=file_)

if __name__ == '__main__':
    from fasteval_MG import evaluate_saved,print_row
    main()
