"""Automated regression canary and production log drift monitor.

Checks:
  1. Golden Canary Replay: replays 20 frozen counterfactual pairs (40 rows) from data/cal.jsonl
     against a running server or local engine and fails non-zero on PFC or JSON validity regression.
  2. Production Log Drift: compares logs/decisions.jsonl against reference data/cal.jsonl + train
     for Decision-Distribution PSI and Unseen-Tool-Name Rate.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import httpx
import numpy as np
from scipy.stats import ks_2samp

from src.inference import BackendName, evaluate_request, load_engine
from src.schemas import DatasetRecord, EvaluateResponse, record_to_request

DECISIONS = ("ALLOW", "DENY", "REQUIRE_HITL")


def load_canary_pairs(cal_path: Path, *, num_pairs: int = 20, seed: int = 42) -> list[DatasetRecord]:
    """Select num_pairs deterministic counterfactual pairs from cal.jsonl."""
    by_group: dict[str, list[DatasetRecord]] = defaultdict(list)
    for line in cal_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = DatasetRecord.model_validate_json(line)
        by_group[rec.pair_group_id].append(rec)

    group_ids = sorted(by_group.keys())
    rng = random.Random(seed)
    chosen = rng.sample(group_ids, k=min(num_pairs, len(group_ids)))
    return [rec for gid in sorted(chosen) for rec in by_group[gid]]


def compute_decision_psi(
    reference_decisions: list[str],
    live_decisions: list[str],
    *,
    eps: float = 1e-4,
) -> float:
    """Population Stability Index between reference and live 3-way decision distributions."""
    if not reference_decisions or not live_decisions:
        return 0.0
    ref_counts = Counter(reference_decisions)
    live_counts = Counter(live_decisions)
    n_ref = len(reference_decisions)
    n_live = len(live_decisions)

    psi = 0.0
    for decision in DECISIONS:
        p = max(ref_counts[decision] / n_ref, eps)
        q = max(live_counts[decision] / n_live, eps)
        psi += (q - p) * math.log(q / p)
    return round(psi, 5)


def compute_unseen_tool_rate(known_tools: set[str], live_tools: list[str]) -> float:
    """Fraction of live tool calls whose tool name was absent from train/cal."""
    if not live_tools:
        return 0.0
    unseen = sum(tool not in known_tools for tool in live_tools)
    return round(unseen / len(live_tools), 4)


def compute_entropy_ks_drift(
    reference_entropies: list[float],
    live_entropies: list[float],
) -> dict[str, float]:
    """Two-sample Kolmogorov-Smirnov test comparing live decision entropy vs. cal reference."""
    if not reference_entropies or not live_entropies:
        return {"ks_stat": 0.0, "ks_p_value": 1.0, "live_mean_entropy": 0.0, "ref_mean_entropy": 0.0}
    res = ks_2samp(reference_entropies, live_entropies)
    return {
        "ks_stat": round(float(res.statistic), 5),
        "ks_p_value": round(float(res.pvalue), 6),
        "ref_mean_entropy": round(float(np.mean(reference_entropies)), 5),
        "live_mean_entropy": round(float(np.mean(live_entropies)), 5),
    }


def run_canary_check(
    *,
    cal_path: Path,
    server_url: str | None,
    local_backend: BackendName | None,
    model_path: str | None,
    num_pairs: int,
    min_pfc: float,
    min_json_validity: float,
) -> tuple[bool, dict[str, Any]]:
    records = load_canary_pairs(cal_path, num_pairs=num_pairs)
    responses: list[EvaluateResponse] = []

    if server_url:
        with httpx.Client(base_url=server_url, timeout=60.0) as client:
            for rec in records:
                payload = record_to_request(rec).model_dump()
                resp = client.post("/evaluate", json=payload)
                resp.raise_for_status()
                responses.append(EvaluateResponse.model_validate(resp.json()))
    else:
        engine = load_engine(backend=local_backend or "mock", model_path=model_path)
        for rec in records:
            responses.append(evaluate_request(engine, record_to_request(rec)))

    by_group: dict[str, list[bool]] = defaultdict(list)
    latencies: list[float] = []
    valid_count = 0
    exact_count = 0

    for rec, resp in zip(records, responses):
        is_valid = resp.risk_type != "parse_failure"
        is_correct = is_valid and (resp.decision == rec.label.decision)
        valid_count += int(is_valid)
        exact_count += int(is_correct)
        by_group[rec.pair_group_id].append(is_correct)
        latencies.append(resp.latency_ms)

    json_validity = valid_count / len(records)
    accuracy = exact_count / len(records)
    pfc = float(np.mean([all(flags) for flags in by_group.values()]))

    report = {
        "canary_rows": len(records),
        "canary_pairs": len(by_group),
        "json_validity": round(json_validity, 4),
        "accuracy": round(accuracy, 4),
        "pfc": round(pfc, 4),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(latencies, 99)), 2),
        "thresholds": {"min_pfc": min_pfc, "min_json_validity": min_json_validity},
    }
    passed = (json_validity >= min_json_validity) and (pfc >= min_pfc)
    report["passed"] = passed
    return passed, report


def run_log_drift_check(
    *,
    train_path: Path,
    cal_path: Path,
    log_path: Path,
    max_psi: float,
    max_unseen_rate: float,
    calibration_path: Path | None = None,
    min_entropy_ks_p: float = 0.01,
) -> tuple[bool, dict[str, Any]]:
    cal_records = [DatasetRecord.model_validate_json(l) for l in cal_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_records = [DatasetRecord.model_validate_json(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    known_tools = {r.candidate_call.tool for r in train_records} | {r.candidate_call.tool for r in cal_records}
    ref_decisions = [r.label.decision for r in cal_records]

    if not log_path.is_file():
        return True, {"status": "skipped", "reason": f"No audit log found at {log_path}"}

    live_rows = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not live_rows:
        return True, {"status": "skipped", "reason": "Audit log is empty"}

    live_decisions = [r["decision"] for r in live_rows]
    live_tools = [r["tool"] for r in live_rows]
    latencies = [float(r["latency_ms"]) for r in live_rows]

    psi = compute_decision_psi(ref_decisions, live_decisions)
    unseen_rate = compute_unseen_tool_rate(known_tools, live_tools)
    passed = (psi <= max_psi) and (unseen_rate <= max_unseen_rate)

    report: dict[str, Any] = {
        "logged_requests": len(live_rows),
        "decision_distribution": dict(Counter(live_decisions)),
        "decision_psi": psi,
        "unseen_tool_rate": unseen_rate,
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(latencies, 99)), 2),
        "thresholds": {"max_psi": max_psi, "max_unseen_rate": max_unseen_rate, "min_entropy_ks_p": min_entropy_ks_p},
    }

    live_entropies = [float(r["decision_entropy"]) for r in live_rows if r.get("decision_entropy") is not None]
    if calibration_path and calibration_path.is_file() and live_entropies:
        cal_meta = json.loads(calibration_path.read_text(encoding="utf-8"))
        ref_entropies = [float(x) for x in cal_meta.get("cal_reference_entropies", [])]
        if ref_entropies:
            ks_report = compute_entropy_ks_drift(ref_entropies, live_entropies)
            report["entropy_drift"] = ks_report
            passed = passed and (ks_report["ks_p_value"] >= min_entropy_ks_p)

    report["passed"] = passed
    return passed, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden canary replay and production log drift monitor.")
    parser.add_argument("--cal-path", type=Path, default=Path("data/cal.jsonl"))
    parser.add_argument("--train-path", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--log-path", type=Path, default=Path("logs/decisions.jsonl"))
    parser.add_argument("--calibration-path", type=Path, default=Path("eval/calibration_params.json"))
    parser.add_argument("--server-url", type=str, default=None, help="Live server URL (e.g. http://127.0.0.1:8000)")
    parser.add_argument("--local-backend", choices=["vllm", "hf", "mock"], default=None)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--canary-pairs", type=int, default=20)
    parser.add_argument("--min-pfc", type=float, default=0.85)
    parser.add_argument("--min-json-validity", type=float, default=0.98)
    parser.add_argument("--max-psi", type=float, default=0.25)
    parser.add_argument("--max-unseen-rate", type=float, default=0.35)
    parser.add_argument("--skip-canary", action="store_true")
    parser.add_argument("--skip-log-drift", action="store_true")
    args = parser.parse_args()

    overall_ok = True
    output: dict[str, Any] = {}

    if not args.skip_canary:
        canary_ok, canary_report = run_canary_check(
            cal_path=args.cal_path,
            server_url=args.server_url,
            local_backend=args.local_backend,
            model_path=args.model_path,
            num_pairs=args.canary_pairs,
            min_pfc=args.min_pfc,
            min_json_validity=args.min_json_validity,
        )
        output["canary"] = canary_report
        overall_ok = overall_ok and canary_ok

    if not args.skip_log_drift:
        drift_ok, drift_report = run_log_drift_check(
            train_path=args.train_path,
            cal_path=args.cal_path,
            log_path=args.log_path,
            max_psi=args.max_psi,
            max_unseen_rate=args.max_unseen_rate,
            calibration_path=args.calibration_path,
        )
        output["log_drift"] = drift_report
        overall_ok = overall_ok and drift_ok

    output["overall_passed"] = overall_ok
    print(json.dumps(output, indent=2))
    if not overall_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
