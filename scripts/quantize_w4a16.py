"""Export a packed 4-bit W4A16 (INT4, group_size=128) compressed-tensors checkpoint for vLLM Marlin.

Uses only compressed-tensors (bundled with vLLM) so zero extra quantization packages are required.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import argparse
from pathlib import Path
import time

from compressed_tensors import ModelCompressor
from compressed_tensors.quantization import (
    QuantizationConfig,
    QuantizationStatus,
    apply_quantization_config,
    preset_name_to_scheme,
)
from compressed_tensors.quantization.utils.helpers import compute_dynamic_scales_and_zp
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def quantize_to_w4a16(model_dir: Path, out_dir: Path) -> None:
    t0 = time.perf_counter()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    model.eval()

    qcfg = QuantizationConfig(
        config_groups={"group_0": preset_name_to_scheme("W4A16", targets=["Linear"])},
        ignore=["lm_head"],
        format="pack-quantized",
        quant_method="compressed-tensors",
    )
    apply_quantization_config(model, qcfg)

    quantized_layers = 0
    with torch.inference_mode():
        for module in model.modules():
            scheme = getattr(module, "quantization_scheme", None)
            if scheme is None or scheme.weights is None:
                continue
            scale, zp = compute_dynamic_scales_and_zp(module.weight.data, scheme.weights, module)
            module.weight_scale.data.copy_(scale.to(dtype=module.weight_scale.dtype))
            if hasattr(module, "weight_zero_point") and module.weight_zero_point is not None and zp is not None:
                module.weight_zero_point.data.copy_(zp.to(dtype=module.weight_zero_point.dtype))
            module.quantization_status = QuantizationStatus.FROZEN
            quantized_layers += 1

    compressor = ModelCompressor.from_pretrained_model(model)
    compressor.compress_model(model)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    compressor.update_config(str(out_dir))

    elapsed = round(time.perf_counter() - t0, 2)
    disk_gib = round(sum(p.stat().st_size for p in out_dir.glob("*.safetensors")) / (1024**3), 2)
    print(f"Quantized {quantized_layers} Linear layers to W4A16 in {elapsed}s -> {out_dir} ({disk_gib} GiB safetensors)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize merged BF16 model to W4A16 (INT4 group-128) for vLLM.")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/v0.2/merged"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v0.2/w4a16"))
    args = parser.parse_args()
    quantize_to_w4a16(args.model_dir, args.out_dir)


if __name__ == "__main__":
    main()
