"""Extra evaluations beyond the main train.py run (proposal section 8).

    python evaluate.py --person X2       # score the saved models on a NEW person recorded later
    python evaluate.py --cv              # leave-one-person-out: every person takes a turn as the unseen tester

--person refuses anyone the saved models were trained on, because that would
not be a test on unseen hands.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from psl import config
from psl.dataset import load_dataset, person_split


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--person", help="evaluate the saved models on this (unseen) person's samples")
    mode.add_argument("--cv", action="store_true", help="leave-one-person-out cross-validation (retrains models)")
    p.add_argument("--epochs", type=int, default=config.LSTM_EPOCHS, help="maximum LSTM epochs per fold (--cv)")
    p.add_argument("--augment", type=int, default=0, help="jittered copies per training sample (--cv)")
    p.add_argument("--data-dir", default=str(config.DATA_DIR))
    p.add_argument("--models-dir", default=str(config.MODELS_DIR))
    p.add_argument("--reports-dir", default=str(config.REPORTS_DIR))
    return p.parse_args()


def evaluate_person(args) -> int:
    from psl.evaluation import evaluate_bundle
    from psl.models import ModelBundle

    try:
        bundle = ModelBundle.load(Path(args.models_dir))
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    if args.person in bundle.meta.train_people:
        print(f"Error: the saved models were trained on '{args.person}', so this would not be an unseen-person "
              f"test. Trained on: {', '.join(bundle.meta.train_people)}")
        return 1
    ds = load_dataset(Path(args.data_dir))
    test = ds.subset(ds.persons == args.person)
    if len(test) == 0:
        print(f"Error: no samples for '{args.person}'. People in the dataset: {', '.join(ds.people) or 'none'}")
        return 1
    out_dir = Path(args.reports_dir) / f"eval_{args.person}"
    metrics = evaluate_bundle(bundle, test, out_dir, f"Unseen-person test: {args.person}")
    for name, m in metrics["models"].items():
        print(f"  {name:<14} accuracy {m['accuracy'] * 100:5.1f}%   macro F1 {m['macro_f1']:.2f}")
    print(f"Report: {out_dir / 'results.md'}")
    return 0


def cross_validate(args) -> int:
    from psl.evaluation import evaluate_bundle, write_cv_report
    from psl.training import train_bundle

    ds = load_dataset(Path(args.data_dir))
    people = ds.people
    if len(people) < 2:
        print("Error: cross-validation needs at least two people in the dataset.")
        return 1
    rows = []
    for i, person in enumerate(people, 1):
        print(f"\n[{i}/{len(people)}] Holding out {person}")
        train, test = person_split(ds, person)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            bundle, history = train_bundle(train, person, args.epochs, args.augment, verbose=1)
        m = evaluate_bundle(bundle, test, Path(args.reports_dir) / "cv" / f"fold_{person}",
                            f"Cross-validation fold: unseen {person}", history, len(train))
        row = {"test_person": person, "test_samples": m["test_samples"]}
        for name, r in m["models"].items():
            row[f"{name}_accuracy"] = r["accuracy"]
            row[f"{name}_macro_f1"] = r["macro_f1"]
            print(f"    {name:<14} accuracy {r['accuracy'] * 100:5.1f}%")
        rows.append(row)
    out = Path(args.reports_dir) / "cv"
    df = write_cv_report(rows, out)
    print("\n" + df.to_string(index=False))
    print(f"\nReport: {out / 'results.md'}  (the saved models in models/ were not changed)")
    return 0


def main() -> int:
    args = parse_args()
    return cross_validate(args) if args.cv else evaluate_person(args)


if __name__ == "__main__":
    sys.exit(main())
