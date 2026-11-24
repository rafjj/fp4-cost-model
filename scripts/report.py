"""Render sweep results as one self-contained HTML page (charts + tables) to monitor a run.

    python scripts/report.py results/*.csv            # -> results/report.html
    python scripts/report.py --demo                    # toy-simulator data, to preview the page
    python scripts/report.py results/*.csv --out somewhere.html

Re-run it whenever a sweep has written more rows; open the file in any browser (no server,
no network needed). Numbers come from fp4cost.analysis, the same as analyze_spread.py.
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fp4cost.report import demo_frame, load_results, write_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="*", help="sweep CSVs (default: results/*.csv)")
    ap.add_argument("--out", default="results/report.html")
    ap.add_argument("--demo", action="store_true", help="use toy-simulator data instead of results")
    ap.add_argument("--bare", action="store_true", help="omit <html>/<head>/<body> (for hosts that add them)")
    args = ap.parse_args()

    if args.demo:
        df, sources = demo_frame(), ["fp4cost.synthetic (demo)"]
    else:
        paths = args.csv or sorted(p for p in glob.glob("results/*.csv") if not p.endswith("rq3_detail.csv"))
        if not paths:
            sys.exit("no CSVs given and none in results/; run a sweep first, or use --demo")
        df, sources = load_results(paths), [os.path.basename(p) for p in paths]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_report(df, args.out, sources, demo=args.demo, bare=args.bare)
    print(f"wrote {args.out} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
