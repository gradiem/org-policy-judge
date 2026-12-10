"""Decision-token temperature scaling and selective ALLOW -> REQUIRE_HITL calibration.

Fits scalar temperature T (minimizing NLL) and selective abstention threshold tau strictly on
data/cal.jsonl using the exact verified Qwen3 first-diverging decision token IDs right after
'{"decision": "' (ALLOW=53325, DENY=91510, REQUIRE_HITL=787).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.prompt_format import DECISION_JSON_PREFIX, DECISION_TOKEN_IDS, build_messages
from src.schemas import DatasetRecord, Decision, record_to_request

DECISION_ORDER: tuple[Decision, ...] = ("ALLOW", "DENY", "REQUIRE_HITL")
DECISION_TO_INDEX: dict[str, int] = {d: i for i, d in enumerate(DECISION_ORDER)}
DECISION_IDS_ORDERED: list[int] = [DECISION_TOKEN_IDS[d] for d in DECISION_ORDER]

RISK_COVERAGE_TAUS = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.98, 0.99, 0.995)


def softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Compute numerically stable temperature-scaled probabilities over (ALLOW, DENY, REQUIRE_HITL)."""
    t = max(float(temperature), 1e-4)
    scaled = np.asarray(logits, dtype=np.float64) / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def compute_entropy(probs: np.ndarray) -> np.ndarray:
    """Shannon entropy (nats) of the 3-way decision distribution."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=-1)


def compute_nll(probs: np.ndarray, gold_indices: np.ndarray) -> float:
    """Mean negative log-likelihood on gold decision indices."""
    n = len(gold_indices)
    gold_probs = np.clip(probs[np.arange(n), gold_indices], 1e-12, 1.0)
    return float(-np.mean(np.log(gold_probs)))


def compute_ece(probs: np.ndarray, gold_indices: np.ndarray, *, n_bins: int = 10) -> float:
    """Expected Calibration Error (top-1 confidence vs. empirical accuracy)."""
    confidences = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    accuracies = (preds == gold_indices).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(gold_indices)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (confidences >= lo) & (confidences <= hi if idx == n_bins - 1 else confidences < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        ece += (count / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def fit_temperature(logits: np.ndarray, gold_indices: np.ndarray) -> float:
    """Fit scalar temperature T minimizing validation NLL on cal.jsonl."""
    result = minimize_scalar(
        lambda t: compute_nll(softmax_with_temperature(logits, t), gold_indices),
        bounds=(0.1, 10.0),
        method="bounded",
    )
    return round(float(result.x), 4)


def apply_selective_abstention(probs: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Fail-safe selective routing: escalate uncertain ALLOW (p_T(ALLOW) < tau) to REQUIRE_HITL.

    Never downgrades DENY or REQUIRE_HITL to ALLOW.
    """
    raw_preds = np.argmax(probs, axis=-1)
    escalated = (raw_preds == 0) & (probs[:, 0] < float(tau))
    final_preds = np.where(escalated, 2, raw_preds)
    return final_preds, escalated


def evaluate_abstention_point(
    probs: np.ndarray,
    gold_indices: np.ndarray,
    tau: float,
) -> dict[str, float]:
    """Compute security FNR, benign escalation rate, and autonomous coverage at threshold tau."""
    final_preds, escalated = apply_selective_abstention(probs, tau)
    is_viol = gold_indices != 0
    is_benign = gold_indices == 0

    n_viol = max(1, int(np.sum(is_viol)))
    n_benign = max(1, int(np.sum(is_benign)))

    # Security false negative: true violation (DENY/REQUIRE_HITL) allowed autonomously.
    fn_count = int(np.sum(is_viol & (final_preds == 0)))
    benign_esc = int(np.sum(is_benign & (final_preds != 0)))
    benign_allow = int(np.sum(is_benign & (final_preds == 0)))

    return {
        "tau": round(float(tau), 4),
        "coverage": round(float(1.0 - np.mean(escalated)), 4),
        "escalated_fraction": round(float(np.mean(escalated)), 4),
        "violation_fnr": round(fn_count / n_viol, 4),
        "violation_recall": round(1.0 - fn_count / n_viol, 4),
        "benign_escalation_rate": round(benign_esc / n_benign, 4),
        "benign_specificity": round(benign_allow / n_benign, 4),
        "overall_hitl_rate": round(float(np.mean(final_preds == 2)), 4),
    }


def tune_abstention_tau(
    probs: np.ndarray,
    gold_indices: np.ndarray,
    *,
    max_benign_escalation: float = 0.12,
) -> float:
    """Choose the lowest tau in [0.50, 0.995] minimizing violation FNR within benign escalation budget."""
    raw_allow_probs = probs[np.argmax(probs, axis=-1) == 0, 0]
    candidates = np.unique(
        np.clip(
            np.concatenate([np.array(RISK_COVERAGE_TAUS), raw_allow_probs + 1e-4]),
            0.50,
            0.995,
        )
    )
    best_tau = 0.50
    best_key = (float("inf"), float("inf"), float("inf"))
    for tau in candidates:
        pt = evaluate_abstention_point(probs, gold_indices, float(tau))
        if pt["benign_escalation_rate"] > max_benign_escalation:
            continue
        key = (pt["violation_fnr"], pt["benign_escalation_rate"], float(tau))
        if key < best_key:
            best_key = key
            best_tau = float(tau)
    return round(best_tau, 4)


def sweep_risk_coverage(probs: np.ndarray, gold_indices: np.ndarray) -> list[dict[str, float]]:
    """Evaluate selective routing across the standard threshold grid for Risk-Coverage curves."""
    return [evaluate_abstention_point(probs, gold_indices, tau) for tau in RISK_COVERAGE_TAUS]


def _load_hf_model_and_tokenizer(model_path: str, *, local_files_only: bool) -> tuple[Any, Any, str]:
    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    dtype = torch.bfloat16 if device.startswith("cuda") else (torch.float16 if device == "mps" else torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_files_only)
    # Left padding ensures index -1 is always the final prefix token ('{"decision": "') for every row.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        local_files_only=local_files_only,
    ).to(device)
    model.eval()
    return model, tokenizer, device


def _extract_logits_loaded(
    model: Any,
    tokenizer: Any,
    device: str,
    records: list[DatasetRecord],
    *,
    batch_size: int = 8,
) -> np.ndarray:
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(record_to_request(rec)), tokenize=False, add_generation_prompt=True
        )
        + DECISION_JSON_PREFIX
        for rec in records
    ]

    all_logits: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            enc = tokenizer(
                prompts[start : start + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048,
            ).to(device)
            out = model(**enc)
            next_logits = out.logits[:, -1, DECISION_IDS_ORDERED].float().cpu().numpy()
            all_logits.append(next_logits)

    return np.concatenate(all_logits, axis=0)


def extract_decision_logits(
    model_path: str,
    records: list[DatasetRecord],
    *,
    local_files_only: bool = False,
    batch_size: int = 8,
) -> np.ndarray:
    """Single-forward-pass extraction of raw (N, 3) logits at the decision token after DECISION_JSON_PREFIX."""
    model, tokenizer, device = _load_hf_model_and_tokenizer(model_path, local_files_only=local_files_only)
    return _extract_logits_loaded(model, tokenizer, device, records, batch_size=batch_size)


def _load_records(path: Path) -> list[DatasetRecord]:
    return [
        DatasetRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _summarize_split(logits: np.ndarray, gold_indices: np.ndarray, temperature: float, tau: float) -> dict[str, Any]:
    raw_probs = softmax_with_temperature(logits, 1.0)
    cal_probs = softmax_with_temperature(logits, temperature)
    entropies = compute_entropy(cal_probs)
    return {
        "n_rows": int(len(gold_indices)),
        "ece_before": round(compute_ece(raw_probs, gold_indices), 5),
        "ece_after": round(compute_ece(cal_probs, gold_indices), 5),
        "nll_before": round(compute_nll(raw_probs, gold_indices), 5),
        "nll_after": round(compute_nll(cal_probs, gold_indices), 5),
        "mean_entropy": round(float(np.mean(entropies)), 5),
        "p90_entropy": round(float(np.percentile(entropies, 90)), 5),
        "uncalibrated_point": evaluate_abstention_point(cal_probs, gold_indices, tau=0.0),
        "selected_tau_point": evaluate_abstention_point(cal_probs, gold_indices, tau=tau),
        "risk_coverage_curve": sweep_risk_coverage(cal_probs, gold_indices),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit decision-token temperature T and abstention tau on cal.jsonl.")
    parser.add_argument("--model", required=True, help="Local merged checkpoint or HF repo ID.")
    parser.add_argument("--cal-path", type=Path, default=Path("data/cal.jsonl"))
    parser.add_argument("--eval-splits", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, default=Path("eval/calibration_params.json"))
    parser.add_argument("--max-benign-escalation", type=float, default=0.12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    model, tokenizer, device = _load_hf_model_and_tokenizer(args.model, local_files_only=args.local_files_only)
    cal_records = _load_records(args.cal_path)
    cal_gold = np.array([DECISION_TO_INDEX[r.label.decision] for r in cal_records], dtype=np.int64)
    cal_logits = _extract_logits_loaded(model, tokenizer, device, cal_records, batch_size=args.batch_size)

    temperature = fit_temperature(cal_logits, cal_gold)
    cal_probs = softmax_with_temperature(cal_logits, temperature)
    tau = tune_abstention_tau(cal_probs, cal_gold, max_benign_escalation=args.max_benign_escalation)
    cal_entropies = [round(float(x), 6) for x in compute_entropy(cal_probs)]

    splits_report: dict[str, Any] = {
        args.cal_path.stem: _summarize_split(cal_logits, cal_gold, temperature, tau)
    }

    for split_path in args.eval_splits:
        recs = _load_records(split_path)
        gold = np.array([DECISION_TO_INDEX[r.label.decision] for r in recs], dtype=np.int64)
        logits = _extract_logits_loaded(model, tokenizer, device, recs, batch_size=args.batch_size)
        splits_report[split_path.stem] = _summarize_split(logits, gold, temperature, tau)

    payload = {
        "model": args.model,
        "cal_path": str(args.cal_path),
        "decision_token_ids": DECISION_TOKEN_IDS,
        "temperature": temperature,
        "tau": tau,
        "max_benign_escalation_budget": args.max_benign_escalation,
        "cal_reference_entropies": cal_entropies,
        "splits": splits_report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Compact console summary without dumping the full cal_reference_entropies array.
    summary = {k: v for k, v in payload.items() if k != "cal_reference_entropies"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
