"""Training utilities: logging, checkpointing, metric aggregation."""
import json
import os
from typing import Dict, List
from datetime import datetime


def log_metrics(metrics: Dict, step: int, log_dir: str = "outputs/logs"):
    """Append metrics to a JSONL log file."""
    os.makedirs(log_dir, exist_ok=True)
    entry = {"step": step, "timestamp": datetime.now().isoformat(), **metrics}
    with open(os.path.join(log_dir, "training_metrics.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")


def aggregate_eval_metrics(results: List[Dict]) -> Dict:
    """Compute mean and std of evaluation metrics across episodes."""
    if not results:
        return {}

    keys = results[0].keys()
    agg = {}
    for key in keys:
        vals = [r[key] for r in results if isinstance(r.get(key), (int, float))]
        if vals:
            import numpy as np
            agg[f"{key}_mean"] = float(np.mean(vals))
            agg[f"{key}_std"] = float(np.std(vals))
    return agg


def format_metrics_table(baseline: Dict, trained: Dict) -> str:
    """Format comparison table as markdown."""
    lines = ["| Metric | Baseline | Trained | Improvement |", "|--------|----------|---------|-------------|"]
    for key in baseline:
        if key.endswith("_mean"):
            name = key.replace("_mean", "")
            b = baseline[key]
            t = trained.get(key, 0)
            imp = ((t - b) / abs(b) * 100) if b != 0 else 0
            lines.append(f"| {name} | {b:.3f} | {t:.3f} | {imp:+.1f}% |")
    return "\n".join(lines)
