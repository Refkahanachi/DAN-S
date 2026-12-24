"""Command-line entry point for all manuscript experiments."""
from pathlib import Path
import argparse
from config import DATASETS, SEEDS, SECTIONS, NUM_EPOCHS
from experiments import run_all

def parse_args(argv=None):
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description="DAN-S manuscript experiments on fixed published splits")
    parser.add_argument("--datasets",nargs="+",choices=list(DATASETS),default=list(DATASETS))
    parser.add_argument("--sections",nargs="+",choices=SECTIONS,default=list(SECTIONS))
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    parser.add_argument("--epochs",type=int,default=NUM_EPOCHS,help="Use fewer epochs only for a smoke test.")
    parser.add_argument("--data-dir",type=Path,default=root/"data")
    parser.add_argument("--splits-dir",type=Path,default=root/"splits")
    parser.add_argument("--output-dir",type=Path,default=root/"results")
    parser.add_argument("--select-from-validation",action="store_true",help="Use freshly selected k/tau instead of published values; requires section 4.3.2 and all five seeds.")
    args=parser.parse_args(argv)
    if args.epochs<1: parser.error("--epochs must be positive")
    if len(set(args.seeds))!=len(args.seeds) or len(set(args.datasets))!=len(args.datasets) or len(set(args.sections))!=len(args.sections): parser.error("Duplicate arguments")
    if args.select_from_validation and ("4.3.2" not in args.sections or set(args.seeds)!=set(SEEDS) or args.epochs!=NUM_EPOCHS): parser.error("Validation selection requires section 4.3.2, all five seeds and 200 epochs.")
    return args

if __name__=="__main__":
    run_all(parse_args())
