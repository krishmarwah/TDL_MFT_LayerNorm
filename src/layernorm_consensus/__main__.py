"""Run, render, and report independently; pipeline performs all three stages."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    for command in ("run","pipeline"):
        p = sub.add_parser(command)
        p.add_argument("--profile",choices=["smoke","paper"],default="smoke")
        p.add_argument("--out",type=Path,required=True)
        p.add_argument("--config",type=Path)
    for command in ("plot","report"):
        p = sub.add_parser(command)
        p.add_argument("--run",type=Path,required=True)
    args = parser.parse_args()
    try:
        if args.command in ("run","pipeline"):
            from .experiments import run
            run(args.out,args.profile,args.config)
        if args.command in ("plot","pipeline"):
            run_path = args.out if args.command=="pipeline" else args.run
            os.environ.setdefault("MPLCONFIGDIR",str(run_path.resolve()/".mplconfig"))
            from .plots import plot
            plot(run_path)
        if args.command in ("report","pipeline"):
            from .report import report
            report(args.out if args.command=="pipeline" else args.run)
    except (ValueError,FileNotFoundError,FileExistsError) as exc:
        parser.exit(2,f"Error: {exc}\n")


if __name__ == "__main__":
    main()
