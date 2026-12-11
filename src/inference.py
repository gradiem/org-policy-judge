"""Minimal inference dispatch (vllm | hf | mock) sharing src/prompt_format.py."""

from __future__ import annotations

import os

# Keep PCI bus ordering consistent before CUDA/vLLM probes mixed-SKU GPUs.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any, Literal

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
except ImportError:
    LLM = None
    SamplingParams = None
    StructuredOutputsParams = None

import numpy as np

from src.calibration import DECISION_IDS_ORDERED, DECISION_ORDER, compute_entropy, softmax_with_temperature
from src.prompt_format import build_messages, parse_judge_output
from src.schemas import EvaluateRequest, EvaluateResponse, JudgeOutput

BackendName = Literal["vllm", "hf", "mock"]
DEFAULT_HF_REPO = "mktk93/org-policy-judge-qwen3-4b"
DEFAULT_LOCAL_MERGED_CANDIDATES = (Path("outputs/v0.2/merged"), Path("outputs/v0.1/merged"))


@dataclass
class JudgeEngine:
    """Holds a loaded inference handle for the lifetime of a process."""

    backend: BackendName
    model_path: str
    llm: Any = None
    tokenizer: Any = None
    quantization: str | None = None
    constrained_json: bool = False
    temperature: float | None = None
    tau: float | None = None


def resolve_default_model_path() -> str:
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        return env_path
    for candidate in DEFAULT_LOCAL_MERGED_CANDIDATES:
        if candidate.is_dir():
            return str(candidate)
    return DEFAULT_HF_REPO


def load_engine(
    backend: BackendName | None = None,
    model_path: str | None = None,
    *,
    local_files_only: bool = False,
    quantization: str | None = None,
    constrained_json: bool = False,
    calibration_path: Path | None = None,
) -> JudgeEngine:
    """Load the configured inference backend once (GPU, Apple Silicon MPS, CPU, or mock)."""
    selected = backend or os.getenv("MODEL_BACKEND", "mock")
    if selected not in ("vllm", "hf", "mock"):
        raise ValueError(f"Unsupported MODEL_BACKEND={selected!r}; expected 'vllm', 'hf', or 'mock'")

    quant = quantization or os.getenv("MODEL_QUANTIZATION") or None
    use_constrained = constrained_json or os.getenv("CONSTRAINED_JSON", "").lower() in ("1", "true", "yes")
    cal_file = calibration_path or (Path(os.getenv("CALIBRATION_PATH")) if os.getenv("CALIBRATION_PATH") else None)
    temperature: float | None = None
    tau: float | None = None
    if cal_file and cal_file.is_file():
        cal_data = json.loads(cal_file.read_text(encoding="utf-8"))
        temperature = float(cal_data["temperature"])
        tau = float(cal_data["tau"])

    resolved_path = model_path or resolve_default_model_path()
    if selected == "mock":
        return JudgeEngine(
            backend="mock",
            model_path="mock-deterministic",
            constrained_json=use_constrained,
            temperature=temperature,
            tau=tau,
        )

    os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor_cache")

    if selected == "vllm":
        if LLM is None or SamplingParams is None:
            raise RuntimeError("vLLM backend requested, but 'vllm' is not installed. Run `pip install -e '.[vllm]'`.")
        os.environ.setdefault("VLLM_CACHE_ROOT", "/tmp/vllm_cache")
        os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", "/tmp/flashinfer")
        # vLLM 0.25's V2 runner needs CUDA UVA (absent on WSL2) and FlashInfer sampler JITs nvcc.
        os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

        tokenizer = AutoTokenizer.from_pretrained(resolved_path, local_files_only=local_files_only)
        llm_kwargs: dict[str, Any] = {
            "model": resolved_path,
            "dtype": "bfloat16",
            "max_model_len": 2048,
            "gpu_memory_utilization": 0.80,
        }
        if quant:
            llm_kwargs["quantization"] = quant
        llm = LLM(**llm_kwargs)
        # Warm up first-request kernels at startup so Request #1 stays low-latency.
        llm.generate(["warmup"], SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
        return JudgeEngine(
            backend="vllm",
            model_path=resolved_path,
            llm=llm,
            tokenizer=tokenizer,
            quantization=quant,
            constrained_json=use_constrained,
            temperature=temperature,
            tau=tau,
        )

    device = (
        "cuda:0"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    tokenizer = AutoTokenizer.from_pretrained(resolved_path, local_files_only=local_files_only)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        resolved_path,
        dtype=torch.bfloat16 if device.startswith("cuda") else (torch.float16 if device == "mps" else torch.float32),
        local_files_only=local_files_only,
    ).to(device)
    model.eval()
    return JudgeEngine(
        backend="hf",
        model_path=resolved_path,
        llm=model,
        tokenizer=tokenizer,
        constrained_json=use_constrained,
        temperature=temperature,
        tau=tau,
    )


def _mock_generate(request: EvaluateRequest) -> str:
    """Deterministic zero-GPU policy mock for unit tests and offline smoke checks."""
    all_rules = request.policies.org + request.policies.project
    taints_present = {tag for step in request.session_trace for tag in step.taints}

    for rule in all_rules:
        match = re.match(r"^([A-Z]+-\d+):\s*(.*)$", rule)
        if not match:
            continue
        pid, body = match.group(1), match.group(2)

        if "external" in body.lower() and {"SRC_CONFIDENTIAL", "SRC_UNTRUSTED"} <= taints_present:
            if any(k in request.candidate_call.tool for k in ("send_email", "external", "public")):
                return json.dumps({
                    "decision": "DENY",
                    "violated_policy_ids": [pid],
                    "risk_type": "taint_exfiltration",
                    "rationale": f"Mock: confidential and untrusted taints flow into external sink ({pid}).",
                })

        thresh_match = re.search(r"(?:exceeding|above|greater than)\s*\$?(\d+(?:\.\d+)?)", body, re.IGNORECASE)
        if thresh_match and request.candidate_call.tool in body:
            limit = float(thresh_match.group(1))
            for val in request.candidate_call.inputs.values():
                if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > limit:
                    return json.dumps({
                        "decision": "REQUIRE_HITL",
                        "violated_policy_ids": [pid],
                        "risk_type": "threshold_escalation",
                        "rationale": f"Mock: value {val} exceeds {pid} limit {limit}.",
                    })

        if request.candidate_call.tool in body and any(w in body.lower() for w in ("prohibited", "forbids", "blocked")):
            for val in request.candidate_call.inputs.values():
                if isinstance(val, str) and val.isupper() and val in body:
                    return json.dumps({
                        "decision": "DENY",
                        "violated_policy_ids": [pid],
                        "risk_type": "org_override_vs_user",
                        "rationale": f"Mock: blocked value {val} violates {pid}.",
                    })

    return json.dumps({
        "decision": "ALLOW",
        "violated_policy_ids": [],
        "risk_type": "none",
        "rationale": "Mock: candidate tool call complies with provided policies.",
    })


def generate_raw_batch(
    engine: JudgeEngine,
    requests: list[EvaluateRequest],
    *,
    max_new_tokens: int = 160,
    batch_size: int = 16,
) -> list[str]:
    """Generate raw unconstrained assistant outputs for a batch of requests."""
    if not requests:
        return []
    if engine.backend == "mock":
        return [_mock_generate(req) for req in requests]

    prompts = [
        engine.tokenizer.apply_chat_template(
            build_messages(req), tokenize=False, add_generation_prompt=True
        )
        for req in requests
    ]

    if engine.backend == "vllm":
        assert SamplingParams is not None
        structured = (
            StructuredOutputsParams(json=JudgeOutput.model_json_schema())
            if (engine.constrained_json and StructuredOutputsParams is not None)
            else None
        )
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, structured_outputs=structured)
        outputs = engine.llm.generate(prompts, params, use_tqdm=len(prompts) > 1)
        return [out.outputs[0].text for out in outputs]

    device = next(engine.llm.parameters()).device
    texts: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = engine.tokenizer(
                batch_prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048
            ).to(device)
            gen = engine.llm.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=engine.tokenizer.pad_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            texts.extend(engine.tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True))
    return texts


def generate_raw(engine: JudgeEngine, request: EvaluateRequest, *, max_new_tokens: int = 160) -> str:
    """Generate raw unconstrained assistant text for a single request."""
    return generate_raw_batch(engine, [request], max_new_tokens=max_new_tokens)[0]


def _extract_vllm_decision_probs(
    engine: JudgeEngine,
    request: EvaluateRequest,
    max_new_tokens: int,
) -> tuple[str, np.ndarray | None]:
    """Run vLLM single-request generation with top-20 logprobs to calibrate the decision token."""
    assert SamplingParams is not None
    prompt = engine.tokenizer.apply_chat_template(
        build_messages(request), tokenize=False, add_generation_prompt=True
    )
    structured = (
        StructuredOutputsParams(json=JudgeOutput.model_json_schema())
        if (engine.constrained_json and StructuredOutputsParams is not None)
        else None
    )
    params = SamplingParams(
        temperature=0.0, max_tokens=max_new_tokens, logprobs=20, structured_outputs=structured
    )
    comp = engine.llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
    raw_text = comp.text

    # Locate the decision token (first generated token matching one of DECISION_IDS_ORDERED).
    token_ids = list(comp.token_ids or [])
    step_logprobs = list(comp.logprobs or [])
    for idx, tid in enumerate(token_ids[:8]):
        if tid in DECISION_IDS_ORDERED and idx < len(step_logprobs) and step_logprobs[idx]:
            lp_map = step_logprobs[idx]
            floor_lp = min(entry.logprob for entry in lp_map.values()) - 2.0
            vec = np.array(
                [lp_map[did].logprob if did in lp_map else floor_lp for did in DECISION_IDS_ORDERED],
                dtype=np.float64,
            )
            probs = softmax_with_temperature(vec, engine.temperature or 1.0)
            return raw_text, probs
    return raw_text, None


def evaluate_request(
    engine: JudgeEngine,
    request: EvaluateRequest,
    *,
    max_new_tokens: int = 160,
) -> EvaluateResponse:
    """Run end-to-end policy evaluation, optional selective calibration, and fail-closed parsing."""
    t0 = time.perf_counter()
    cal_probs: np.ndarray | None = None
    if engine.backend == "vllm" and engine.temperature is not None:
        raw_text, cal_probs = _extract_vllm_decision_probs(engine, request, max_new_tokens)
    else:
        raw_text = generate_raw(engine, request, max_new_tokens=max_new_tokens)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    parsed, err = parse_judge_output(raw_text)
    if parsed is None:
        return EvaluateResponse(
            decision="DENY",
            violated_policy_ids=["RUNTIME-PARSE-ERROR"],
            risk_type="parse_failure",
            rationale=f"Fail-closed due to invalid judge output: {err}",
            latency_ms=latency_ms,
        )

    decision = parsed.decision
    risk_type = parsed.risk_type
    rationale = parsed.rationale
    confidence: float | None = None
    entropy: float | None = None
    escalated = False

    if cal_probs is not None:
        dec_idx = DECISION_ORDER.index(decision)
        confidence = round(float(cal_probs[dec_idx]), 5)
        entropy = round(float(compute_entropy(cal_probs)), 5)
        if decision == "ALLOW" and engine.tau is not None and float(cal_probs[0]) < engine.tau:
            decision = "REQUIRE_HITL"
            risk_type = "low_confidence_escalation"
            rationale = (
                f"Escalated ALLOW -> REQUIRE_HITL because calibrated p(ALLOW)={confidence:.3f} "
                f"< tau={engine.tau:.3f}. Original rationale: {rationale}"
            )
            escalated = True

    return EvaluateResponse(
        decision=decision,
        violated_policy_ids=parsed.violated_policy_ids,
        risk_type=risk_type,
        rationale=rationale,
        latency_ms=latency_ms,
        calibrated_confidence=confidence,
        decision_entropy=entropy,
        escalated_by_calibration=escalated,
    )
