"""Export evaluation tables/plots from recorded metrics_v2.json (no retraining).

If --csv is provided and exists, also recomputes metrics with the shipped model.
Without CSV, only recorded holdout metrics are exported (honest limitation).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CLASSES = ("Normal", "PortScan", "DDoS", "BruteForce")


def confusion_fp_fn(cm: list[list[int]], classes: tuple[str, ...]) -> dict:
    out = {}
    for i, name in enumerate(classes):
        tp = cm[i][i]
        fn = sum(cm[i]) - tp
        fp = sum(cm[r][i] for r in range(len(classes))) - tp
        out[name] = {"tp": tp, "fp": fp, "fn": fn, "support": sum(cm[i])}
    return out


def attack_confusion_focus(cm: list[list[int]], classes: tuple[str, ...]) -> dict:
    idx = {c: i for i, c in enumerate(classes)}
    n = idx["Normal"]
    focus = {}
    for attack in ("PortScan", "DDoS", "BruteForce"):
        a = idx[attack]
        focus[f"Normal→{attack}"] = cm[n][a]
        focus[f"{attack}→Normal"] = cm[a][n]
    return focus


def write_markdown(metrics: dict, out: Path, source: str) -> None:
    after = metrics["calibration_after"]
    cm = after["confusion_matrix"]
    report = after["report"]
    fpfn = confusion_fp_fn(cm, CLASSES)
    focus = attack_confusion_focus(cm, CLASSES)
    lines = [
        "# Exported model evaluation (v2)",
        "",
        f"Source: `{source}`",
        f"Artifact SHA-256: `{metrics.get('artifact_sha256', 'n/a')}`",
        f"Independent capture validation: `{metrics.get('independent_capture_validation')}`",
        "",
        "## Headline metrics (held-out test, after calibration)",
        "",
        f"- Accuracy: **{report['accuracy']:.6f}**",
        f"- Macro F1: **{after['f1_macro']:.6f}**",
        f"- Weighted F1: **{report['weighted avg']['f1-score']:.6f}**",
        f"- Log loss: {after['log_loss']:.6f}",
        f"- Brier (multiclass sum): {after['brier_multiclass']:.6f}",
        f"- ECE (10 bins): {after['ece_10_bins']:.6f}",
        "",
        "## Per-class",
        "",
        "| Class | Support | Precision | Recall | F1 | TP | FP | FN |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in CLASSES:
        r = report[name]
        s = fpfn[name]
        lines.append(
            f"| {name} | {int(r['support'])} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1-score']:.4f} | {s['tp']} | {s['fp']} | {s['fn']} |"
        )
    lines += [
        "",
        "## Confusion matrix (rows = true, cols = predicted)",
        "",
        "| True \\ Pred | " + " | ".join(CLASSES) + " |",
        "| --- | " + " | ".join(["---:"] * len(CLASSES)) + " |",
    ]
    for i, name in enumerate(CLASSES):
        lines.append("| " + name + " | " + " | ".join(str(cm[i][j]) for j in range(len(CLASSES))) + " |")
    lines += [
        "",
        "## Critical misclassification focus",
        "",
    ]
    for k, v in focus.items():
        lines.append(f"- {k}: **{v}**")
    lines += [
        "",
        "## Limitations (from training metadata)",
        "",
    ]
    for item in metrics.get("limitations", []):
        lines.append(f"- {item}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def try_matplotlib(cm: list[list[int]], report: dict, out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:  # pragma: no cover
        (out_dir / "plot_skipped.txt").write_text(f"matplotlib unavailable: {exc}\n", encoding="utf-8")
        return

    arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test, calibrated v2)")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    names = list(CLASSES)
    precision = [report[n]["precision"] for n in names]
    recall = [report[n]["recall"] for n in names]
    f1 = [report[n]["f1-score"] for n in names]
    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width, precision, width, label="Precision")
    ax.bar(x, recall, width, label="Recall")
    ax.bar(x + width, f1, width, label="F1")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-class Precision / Recall / F1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "per_class_prf.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=Path("models/metrics_v2.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/evaluation"))
    parser.add_argument("--csv", type=Path, default=None, help="Optional labelled CSV for live recompute")
    parser.add_argument("--model", type=Path, default=Path("models/ndr_classifier_v2.joblib"))
    args = parser.parse_args()

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_markdown(metrics, args.out_dir / "metrics_tables.md", str(args.metrics))
    try_matplotlib(metrics["calibration_after"]["confusion_matrix"],
                   metrics["calibration_after"]["report"], args.out_dir)

    status = {
        "recorded_metrics_exported": True,
        "csv_recompute": False,
        "csv_path": str(args.csv) if args.csv else None,
        "reason_if_blocked": None,
    }
    if args.csv is None or not args.csv.is_file():
        status["reason_if_blocked"] = (
            "Independent CSV not present; threshold sweep and live metric recompute BLOCKED. "
            "Recorded holdout metrics from training were exported instead."
        )
    else:
        # Live recompute path kept for when dataset is restored.
        from ndr_ml.evaluate import evaluate_csv  # type: ignore
        status["csv_recompute"] = True
        live = evaluate_csv(args.model, args.csv)
        (args.out_dir / "live_recompute.json").write_text(
            json.dumps(live, indent=2), encoding="utf-8"
        )

    (args.out_dir / "export_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
