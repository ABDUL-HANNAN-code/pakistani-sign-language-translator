"""Show how much data has been recorded, per sign and per person (proposal section 7).

    python dataset_summary.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from psl import config
from psl.dataset import count_table, load_dataset


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(config.DATA_DIR))
    args = p.parse_args()

    ds = load_dataset(Path(args.data_dir))
    if len(ds) == 0:
        print(f"No samples yet in {args.data_dir}. Start with:  python collect_data.py --person A")
        return 0
    table = count_table(ds)
    print(f"{len(ds)} samples, {len(ds.people)} people, {len(table)} signs  (folder: {args.data_dir})\n")
    print(table.to_string(), "\n")

    target = config.TARGET_SAMPLES_PER_SIGN
    print(f"Progress towards ~{target} samples per sign:")
    for sign in config.VOCABULARY:
        n = int(table.loc[sign.key, "TOTAL"]) if sign.key in table.index else 0
        filled = min(20, round(20 * n / target))
        print(f"  {sign.label:<10} {'#' * filled}{'.' * (20 - filled)} {n:4d}/{target}"
              f"{'  (none yet)' if n == 0 else ''}")

    print("\nRecording conditions (samples):")
    print(pd.crosstab(pd.Series(ds.lighting, name="lighting"), pd.Series(ds.distance, name="distance")).to_string())
    if config.DEFAULT_TEST_PERSON not in ds.people:
        print(f"\nNote: no data yet for the default unseen test person '{config.DEFAULT_TEST_PERSON}'.")
    if ds.skipped:
        print(f"\n{len(ds.skipped)} incomplete samples were skipped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
