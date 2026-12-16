"""Evaluation and reporting (proposal section 8).

Every model is scored on the same held-out person with:
accuracy, per-sign precision / recall / F1, confusion matrix,
latency per prediction and training time. Results are broken down
per sign, per sign type (static / dynamic) and per recording condition
(lighting, distance), so weak spots are visible.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, features
from .dataset import LandmarkDataset
from .models import DISPLAY_NAMES, MODEL_NAMES, ModelBundle, encode, lstm_predict_proba, restrict, rf_predict_proba


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def score(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    idx = list(range(len(labels)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=idx, zero_division=0)
    present = s > 0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else float("nan"),
        "macro_f1": float(f[present].mean()) if present.any() else float("nan"),
        "per_sign": pd.DataFrame({"sign": labels, "precision": p, "recall": r, "f1": f, "support": s}),
        "confusion": confusion_matrix(y_true, y_pred, labels=idx),
    }


def group_accuracy(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict[str, dict]:
    out = {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        out[str(g)] = {"accuracy": float((y_true[m] == y_pred[m]).mean()), "samples": int(m.sum())}
    return out


def measure_latency(bundle: ModelBundle, ds: LandmarkDataset, repeats: int = 200) -> dict[str, dict]:
    """Milliseconds for ONE live prediction (feature prep + model), like in the demo."""
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(ds), size=repeats)
    mirror = bundle.meta.mirror_left_hand

    def rf_once(i):
        f = features.normalize_frames(ds.points[i, -1], ds.is_left[i], mirror)
        return rf_predict_proba(bundle.rf, f, bundle.n_labels)

    def lstm_once(i):
        s = features.sequence_features(ds.points[i], ds.is_left[i], mirror)
        return lstm_predict_proba(bundle.lstm, s)

    dynamic = bundle.dynamic_classes

    def hybrid_once(i):
        s = features.sequence_features(ds.points[i], ds.is_left[i], mirror)
        thr = bundle.meta.motion_threshold
        if thr is not None and features.motion_score(s) < thr:
            return restrict(rf_predict_proba(bundle.rf, s[-1, :config.FRAME_FEATURES], bundle.n_labels), ~dynamic)
        return restrict(lstm_predict_proba(bundle.lstm, s), dynamic)

    results = {}
    for name, fn in (("random_forest", rf_once), ("lstm", lstm_once), ("hybrid", hybrid_once)):
        for i in picks[:10]:   # warm-up (first TensorFlow call is slow)
            fn(i)
        times = []
        for i in picks:
            t0 = time.perf_counter()
            fn(i)
            times.append((time.perf_counter() - t0) * 1000)
        results[name] = {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}
    return results


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_confusion(cm: np.ndarray, labels: list[str], title: str, path: Path) -> None:
    plt = _plt()
    n = len(labels)
    size = max(5, 0.55 * n + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    row_sums = cm.sum(axis=1, keepdims=True)
    share = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("Predicted sign")
    ax.set_ylabel("True sign")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_history(history: dict, path: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title in ((axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")):
        ax.plot(history.get(key, []), label="training")
        ax.plot(history.get(f"val_{key}", []), label="validation (training people)")
        ax.set_title(f"LSTM {title.lower()} per epoch")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(summary: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(summary))
    ax.bar(x - 0.2, summary["accuracy"], 0.4, label="accuracy", color="#0f8a8a")
    ax.bar(x + 0.2, summary["macro_f1"], 0.4, label="macro F1", color="#e8704f")
    ax.set_xticks(x, summary["model"])
    ax.set_ylim(0, 1.1)
    ax.set_title("Unseen-person results")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    for i, (a, f1) in enumerate(zip(summary["accuracy"], summary["macro_f1"])):
        ax.text(i - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, f1 + 0.01, f"{f1:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Full held-out evaluation
# ---------------------------------------------------------------------------
def _fmt(x: float, pct: bool = True) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x * 100:.1f}%" if pct else f"{x:.2f}"


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


def evaluate_bundle(bundle: ModelBundle, test: LandmarkDataset, out_dir: Path, title: str,
                    history: dict | None = None, train_size: int | None = None) -> dict:
    """Score all three models on `test`, write reports to out_dir, return the metrics."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = bundle.meta.labels
    known = np.isin(test.signs, labels)
    if not known.all():
        unknown = sorted(set(test.signs[~known].tolist()))
        print(f"  ! Ignoring {int((~known).sum())} test samples of signs the models never trained on: {unknown}")
        test = test.subset(known)
    if len(test) == 0:
        raise ValueError("No test samples left to evaluate.")

    y_true = encode(test.signs, labels)
    probs = bundle.predict_dataset(test)
    kinds = np.array([bundle.meta.kinds.get(s, "static") for s in test.signs], dtype=object)
    latency = measure_latency(bundle, test)
    train_secs = bundle.meta.training_seconds

    metrics: dict = {"title": title, "test_people": sorted(set(test.persons.tolist())),
                     "train_people": bundle.meta.train_people, "test_samples": int(len(test)),
                     "train_samples": train_size, "labels": labels,
                     "motion_threshold": bundle.meta.motion_threshold, "models": {}}
    summary_rows, per_sign_tables = [], {}
    for name in MODEL_NAMES:
        if name == "hybrid" and bundle.meta.motion_threshold is None:
            continue
        y_pred = probs[name].argmax(axis=1)
        s = score(y_true, y_pred, labels)
        s["per_sign"].to_csv(out_dir / f"per_sign_{name}.csv", index=False, float_format="%.4f")
        pd.DataFrame(s["confusion"], index=labels, columns=labels).to_csv(out_dir / f"confusion_{name}.csv")
        plot_confusion(s["confusion"], [bundle.meta.display.get(k, k) for k in labels],
                       f"{DISPLAY_NAMES[name]} - unseen person", out_dir / f"confusion_{name}.png")
        per_sign_tables[name] = s["per_sign"]
        metrics["models"][name] = {
            "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
            "by_sign_type": group_accuracy(y_true, y_pred, kinds),
            "by_lighting": group_accuracy(y_true, y_pred, test.lighting),
            "by_distance": group_accuracy(y_true, y_pred, test.distance),
            "latency_ms": latency[name],
            "training_seconds": (train_secs.get("random_forest", 0) + train_secs.get("lstm", 0)
                                 if name == "hybrid" else train_secs.get(name)),
        }
        summary_rows.append({"model": DISPLAY_NAMES[name], "accuracy": s["accuracy"], "macro_f1": s["macro_f1"]})

    if history:
        plot_history(history, out_dir / "lstm_training_curve.png")
    summary = pd.DataFrame(summary_rows)
    plot_comparison(summary, out_dir / "model_comparison.png")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "results.md").write_text(_report(metrics, per_sign_tables, bundle, history), encoding="utf-8")
    return metrics


def _report(metrics: dict, per_sign: dict[str, pd.DataFrame], bundle: ModelBundle, history: dict | None) -> str:
    meta = bundle.meta
    m = metrics["models"]
    names = list(m.keys())
    lines = [f"# {metrics['title']}", ""]
    lines += [f"- **Trained on:** {', '.join(metrics['train_people'])}"
              + (f" ({metrics['train_samples']} samples)" if metrics["train_samples"] else ""),
              f"- **Tested on (never seen in training, tuning or thresholds):** {', '.join(metrics['test_people'])} "
              f"({metrics['test_samples']} samples)",
              f"- **Signs:** {len(meta.labels)} ({', '.join(meta.display.get(k, k) for k in meta.labels)})",
              f"- **Random Forest input:** one frame (frame {config.RF_EVAL_FRAME} of {meta.sequence_length}); "
              f"**LSTM input:** all {meta.sequence_length} frames",
              ""]
    if meta.motion_threshold is not None:
        lines.append(f"- **Hybrid rule:** motion score >= {meta.motion_threshold:.3f} -> LSTM choosing among moving "
                     "signs, otherwise Random Forest choosing among static signs (threshold chosen on training "
                     "people only)")
        lines.append("")

    lines += ["## Summary", ""]
    rows = []
    for n in names:
        lat = m[n]["latency_ms"]
        rows.append({"Model": DISPLAY_NAMES[n], "Accuracy": _fmt(m[n]["accuracy"]),
                     "Macro F1": _fmt(m[n]["macro_f1"], pct=False),
                     "Static signs": _fmt(m[n]["by_sign_type"].get("static", {}).get("accuracy", float("nan"))),
                     "Moving signs": _fmt(m[n]["by_sign_type"].get("dynamic", {}).get("accuracy", float("nan"))),
                     "Latency (median / p95)": f"{lat['median_ms']:.1f} / {lat['p95_ms']:.1f} ms",
                     "Training time": f"{m[n]['training_seconds']:.1f} s" if m[n]["training_seconds"] else "-"})
    lines += [_md_table(pd.DataFrame(rows)), ""]
    if history:
        if meta.lstm_max_epochs and meta.lstm_epochs_run >= meta.lstm_max_epochs:
            lines += [f"LSTM used all {meta.lstm_epochs_run} epochs (validation loss was still improving; "
                      "try a higher --epochs).", ""]
        else:
            lines += [f"LSTM stopped early after {meta.lstm_epochs_run} epochs (validation loss stopped improving; "
                      "best weights kept).", ""]
    lines += ["![comparison](model_comparison.png)", ""]

    lines += ["## Per-sign results", ""]
    for n in names:
        t = per_sign[n].copy()
        t["sign"] = [meta.display.get(k, k) for k in t["sign"]]
        t["type"] = [meta.kinds.get(k, "?") for k in per_sign[n]["sign"]]
        for c in ("precision", "recall", "f1"):
            t[c] = t[c].map(lambda v: f"{v:.2f}")
        lines += [f"### {DISPLAY_NAMES[n]}", "", _md_table(t[["sign", "type", "precision", "recall", "f1", "support"]]),
                  "", f"![confusion matrix](confusion_{n}.png)", ""]

    for key, heading in (("by_lighting", "lighting"), ("by_distance", "camera distance")):
        groups = sorted({g for n in names for g in m[n][key]})
        if len(groups) <= 1:
            continue
        lines += [f"## Accuracy by {heading}", ""]
        rows = []
        for n in names:
            row = {"Model": DISPLAY_NAMES[n]}
            for g in groups:
                v = m[n][key].get(g)
                row[f"{g} (n={v['samples'] if v else 0})"] = _fmt(v["accuracy"]) if v else "-"
            rows.append(row)
        lines += [_md_table(pd.DataFrame(rows)), ""]

    worst = {}
    for n in names:
        t = per_sign[n][per_sign[n]["support"] > 0].sort_values("f1")
        if len(t):
            worst[n] = t.iloc[0]
    if worst:
        lines += ["## Weakest signs", ""]
        for n, row in worst.items():
            lines.append(f"- {DISPLAY_NAMES[n]}: **{meta.display.get(row['sign'], row['sign'])}** "
                         f"(F1 {row['f1']:.2f}) - check its row in the confusion matrix and re-record if needed.")
        lines.append("")
    if history:
        lines += ["## LSTM training curve", "", "![training curve](lstm_training_curve.png)", ""]
    lines += ["---", "Latency = feature preparation + one model prediction on this computer (excludes MediaPipe "
              "hand tracking, which the live app reports separately together with frames per second)."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Leave-one-person-out summary
# ---------------------------------------------------------------------------
def write_cv_report(rows: list[dict], out_dir: Path) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cv_results.csv", index=False, float_format="%.4f")
    lines = ["# Leave-one-person-out cross-validation", "",
             "Each row trains fresh models on everyone else and tests on the named person, so every "
             "result is on hands the models never saw.", ""]
    table = df.copy()
    for c in table.columns:
        if c.endswith("_accuracy"):
            table[c] = table[c].map(lambda v: f"{v * 100:.1f}%")
        elif c.endswith("_macro_f1"):
            table[c] = table[c].map(lambda v: f"{v:.2f}")
    lines += [_md_table(table), ""]
    lines += ["## Mean +/- standard deviation across people", ""]
    agg = []
    for name in MODEL_NAMES:
        col = f"{name}_accuracy"
        if col in df:
            agg.append({"Model": DISPLAY_NAMES[name],
                        "Accuracy": f"{df[col].mean() * 100:.1f}% +/- {df[col].std(ddof=0) * 100:.1f}",
                        "Macro F1": f"{df[f'{name}_macro_f1'].mean():.2f} +/- {df[f'{name}_macro_f1'].std(ddof=0):.2f}"})
    lines += [_md_table(pd.DataFrame(agg)), ""]
    (out_dir / "results.md").write_text("\n".join(lines), encoding="utf-8")
    return df
