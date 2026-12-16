"""Train the Random Forest and the LSTM, then test both on an unseen person.

Proposal sections 6-8: both models train on the same people and are scored on
the same held-out person, who contributes nothing to training, early stopping
or the hybrid's motion threshold.

Examples
    python train.py                      # test person X (default), reports in reports/heldout_X/
    python train.py --test-person F2     # hold out someone else
    python train.py --augment 2          # add 2 jittered copies of each training sample
    python train.py --all-data           # final demo model on everyone (no test score possible)
"""

from __future__ import annotations

import argparse
import sys
import warnings

from psl import config
from psl.dataset import count_table, load_dataset, person_split


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-person", default=config.DEFAULT_TEST_PERSON,
                   help=f"person whose samples are held out for testing (default {config.DEFAULT_TEST_PERSON})")
    p.add_argument("--all-data", action="store_true",
                   help="train on every person for the final demo model (skips the unseen-person test)")
    p.add_argument("--epochs", type=int, default=config.LSTM_EPOCHS, help="maximum LSTM epochs")
    p.add_argument("--augment", type=int, default=0, help="extra jittered copies per training sample (default 0)")
    p.add_argument("--data-dir", default=str(config.DATA_DIR))
    p.add_argument("--models-dir", default=str(config.MODELS_DIR))
    p.add_argument("--reports-dir", default=str(config.REPORTS_DIR))
    p.add_argument("-v", "--verbose", action="store_true", help="show LSTM progress for every epoch")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    from pathlib import Path

    ds = load_dataset(Path(args.data_dir))
    if len(ds) == 0:
        print(f"No samples found in {args.data_dir}. Record some first:  python collect_data.py --person A")
        return 1
    if ds.skipped:
        print(f"  ! Skipped {len(ds.skipped)} incomplete samples (wrong number of frames)")
    print(f"Dataset: {len(ds)} samples, {len(set(ds.signs.tolist()))} signs, people: {', '.join(ds.people)}\n")
    print(count_table(ds).to_string(), "\n")

    from psl.evaluation import evaluate_bundle
    from psl.training import train_bundle

    verbose = 2 if args.verbose else 1
    if args.all_data:
        print("Training the final demo model on ALL people (no unseen-person test in this mode).")
        bundle, _ = train_bundle(ds, None, args.epochs, args.augment, verbose)
        bundle.save(Path(args.models_dir))
        print(f"\nSaved models to {args.models_dir}. Run:  python translate.py")
        print("Report the unseen-person numbers from a normal `python train.py` run, not from this model.")
        return 0

    try:
        train, test = person_split(ds, args.test_person)
    except ValueError as exc:
        print(f"Error: {exc}")
        print("Use --test-person to pick someone who has recorded data, or --all-data for a demo-only model.")
        return 1
    print(f"Train people: {', '.join(train.people)} ({len(train)} samples)")
    print(f"Test person:  {args.test_person} ({len(test)} samples, never used for training)\n")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        bundle, history = train_bundle(train, args.test_person, args.epochs, args.augment, verbose)
    bundle.save(Path(args.models_dir))
    print(f"\nSaved models to {args.models_dir}")

    out_dir = Path(args.reports_dir) / f"heldout_{args.test_person}"
    print(f"Evaluating on unseen person {args.test_person} ...")
    metrics = evaluate_bundle(bundle, test, out_dir, f"Unseen-person test: {args.test_person}", history, len(train))

    print("\n  Model                Accuracy   Macro F1   Latency (median)")
    from psl.models import DISPLAY_NAMES

    for name, m in metrics["models"].items():
        print(f"  {DISPLAY_NAMES[name]:<20} {m['accuracy'] * 100:7.1f}%   {m['macro_f1']:8.2f}   "
              f"{m['latency_ms']['median_ms']:7.2f} ms")
    print(f"\nFull report: {out_dir / 'results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
