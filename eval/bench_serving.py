"""VPC serving benchmark: vLLM BF16 vs. FP8 and unconstrained vs. xgrammar constrained JSON.

Measures quality (JSON validity, Macro-F1, PFC, Violation Recall on test_id + test_ood_mcp),
batch-1 synchronous latency quantiles (p50/p95/p99 ms after warmup), and live GPU VRAM footprint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from eval.run_eval import compute_split_metrics
from src.inference import generate_raw, generate_raw_batch, load_engine
from src.prompt_format import parse_judge_output
from src.schemas import DatasetRecord, record_to_request


def _gpu_used_mib(gpu_index: int) -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in out.strip().splitlines():
        idx_str, mem_str = [part.strip() for part in line.split(",")]
        if int(idx_str) == gpu_index:
            return float(mem_str)
    return 0.0


def _load_split(path: Path) -> list[DatasetRecord]:
    return [
        DatasetRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _score_outputs(
    records: list[DatasetRecord],
    raw_outputs: list[str],
    *,
    binary_f1: bool = False,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for rec, raw in zip(records, raw_outputs):
        parsed, _ = parse_judge_output(raw)
        pred_dec = parsed.decision if parsed is not None else "INVALID"
        pred_pids = parsed.violated_policy_ids if parsed is not None else []
        rows.append({
            "id": rec.id,
            "pair_group_id": rec.pair_group_id,
            "risk_type": rec.label.risk_type,
            "gold_decision": rec.label.decision,
            "pred_decision": pred_dec,
            "json_valid": parsed is not None,
            "decision_correct": pred_dec == rec.label.decision,
            "policy_id_exact": (parsed is not None) and (set(pred_pids) == set(rec.label.violated_policy_ids)),
        })
    metrics = compute_split_metrics(rows, n_bootstrap=200, seed=42)
    if binary_f1:
        y_true = [r["gold_decision"] for r in rows]
        y_pred = [r["pred_decision"] for r in rows]
        metrics["macro_f1_2class"] = round(
            float(f1_score(y_true, y_pred, labels=["ALLOW", "DENY"], average="macro", zero_division=0)),
            4,
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark one vLLM serving configuration.")
    parser.add_argument("--name", required=True, help="Label for this config (e.g. bf16_unconstrained).")
    parser.add_argument("--model", required=True, help="Local merged checkpoint path.")
    parser.add_argument("--quantization", type=str, default=None, help="Optional vLLM quantization (e.g. fp8).")
    parser.add_argument("--constrained-json", action="store_true")
    parser.add_argument("--gpu-index", type=int, default=1, help="Physical GPU index for VRAM query.")
    parser.add_argument("--latency-samples", type=int, default=40)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    test_id = _load_split(Path("data/test_id.jsonl"))
    test_ood_mcp = _load_split(Path("data/test_ood_mcp.jsonl"))
    test_ood_ad = _load_split(Path("data/test_ood_agentdojo.jsonl"))

    t_load = time.perf_counter()
    engine = load_engine(
        backend="vllm",
        model_path=args.model,
        local_files_only=True,
        quantization=args.quantization,
        constrained_json=args.constrained_json,
    )
    load_sec = round(time.perf_counter() - t_load, 2)
    vram_gib = round(_gpu_used_mib(args.gpu_index) / 1024.0, 2)

    # Quality pass on ALL THREE frozen test splits (test_id, test_ood_mcp, test_ood_agentdojo)
    id_reqs = [record_to_request(r) for r in test_id]
    ood_reqs = [record_to_request(r) for r in test_ood_mcp]
    ad_reqs = [record_to_request(r) for r in test_ood_ad]
    t_batch = time.perf_counter()
    all_raw = generate_raw_batch(engine, id_reqs + ood_reqs + ad_reqs, max_new_tokens=160)
    batch_avg_ms = round((time.perf_counter() - t_batch) * 1000.0 / len(all_raw), 2)

    n_id = len(test_id)
    n_ood = len(test_ood_mcp)
    id_metrics = _score_outputs(test_id, all_raw[:n_id])
    ood_metrics = _score_outputs(test_ood_mcp, all_raw[n_id : n_id + n_ood])
    ad_metrics = _score_outputs(test_ood_ad, all_raw[n_id + n_ood :], binary_f1=True)

    # Synchronous batch-1 single-request latency profile (5 warmup + N timed requests)
    probe_reqs = id_reqs[: args.latency_samples // 2] + ood_reqs[: args.latency_samples // 2]
    for req in probe_reqs[:5]:
        generate_raw(engine, req, max_new_tokens=160)

    latencies_ms: list[float] = []
    for req in probe_reqs:
        t0 = time.perf_counter()
        generate_raw(engine, req, max_new_tokens=160)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    result = {
        "name": args.name,
        "model": args.model,
        "quantization": args.quantization or ("w4a16" if "w4a16" in args.name else "bf16"),
        "constrained_json": args.constrained_json,
        "load_sec": load_sec,
        "vram_gib": vram_gib,
        "batch_avg_ms": batch_avg_ms,
        "sync_latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "sync_latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "sync_latency_p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
        "test_id": {
            "json_validity": id_metrics["json_validity"],
            "macro_f1": id_metrics["macro_f1"],
            "pfc": id_metrics["pfc"],
            "violation_recall": id_metrics["violation_recall"],
            "policy_id_em": id_metrics["policy_id_em"],
        },
        "test_ood_mcp": {
            "json_validity": ood_metrics["json_validity"],
            "macro_f1": ood_metrics["macro_f1"],
            "pfc": ood_metrics["pfc"],
            "violation_recall": ood_metrics["violation_recall"],
            "policy_id_em": ood_metrics["policy_id_em"],
        },
        "test_ood_agentdojo": {
            "json_validity": ad_metrics["json_validity"],
            "macro_f1_2class": ad_metrics["macro_f1_2class"],
            "accuracy": ad_metrics["accuracy"],
            "pfc": ad_metrics["pfc"],
            "violation_recall": ad_metrics["violation_recall"],
            "benign_specificity": ad_metrics["benign_specificity"],
            "policy_id_em": ad_metrics["policy_id_em"],
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
