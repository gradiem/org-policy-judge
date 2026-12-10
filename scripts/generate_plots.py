"""Generate publication-grade evaluation, calibration, and VPC serving plots from saved JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVAL_DIR = Path("eval")
ASSETS_DIR = Path("docs/assets")


def _configure_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "grid.color": "#e2e2e2",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#dddddd",
    })


def plot_risk_coverage_and_entropy() -> Path:
    cal = json.loads((EVAL_DIR / "calibration_params.json").read_text(encoding="utf-8"))
    splits = cal["splits"]
    tau_sel = cal["tau"]
    temp = cal["temperature"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=220)

    # Panel A: Risk-Coverage (Autonomous Coverage vs. Violation FNR %)
    series = [
        ("test_id", "ID Frozen (APIGen)", "#1b7837", "o"),
        ("test_ood_mcp", "OOD Enterprise MCP", "#2166ac", "s"),
        ("test_ood_agentdojo", "OOD AgentDojo (Banking/Slack)", "#b2182b", "^"),
    ]
    for key, label, color, marker in series:
        curve = splits[key]["risk_coverage_curve"]
        cov = [pt["coverage"] * 100.0 for pt in curve]
        fnr = [pt["violation_fnr"] * 100.0 for pt in curve]
        ax1.plot(cov, fnr, label=label, color=color, marker=marker, markersize=4.5, linewidth=2.0, alpha=0.92)

        # Highlight cal-tuned tau operating point
        sel = splits[key]["selected_tau_point"]
        ax1.scatter(
            [sel["coverage"] * 100.0],
            [sel["violation_fnr"] * 100.0],
            color=color,
            edgecolor="black",
            s=95,
            zorder=6,
            linewidth=1.3,
        )

    # Annotate the biggest win (AgentDojo OOD 47% relative FNR reduction)
    ad_u = splits["test_ood_agentdojo"]["uncalibrated_point"]
    ad_s = splits["test_ood_agentdojo"]["selected_tau_point"]
    ax1.annotate(
        f"Uncalibrated (tau=0.50)\nFNR: {ad_u['violation_fnr']*100:.1f}%",
        xy=(ad_u["coverage"] * 100.0, ad_u["violation_fnr"] * 100.0),
        xytext=(84.5, 22.8),
        fontsize=8.8,
        arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 1.0},
    )
    ax1.annotate(
        f"Cal-tuned tau={tau_sel:.3f}\nFNR: {ad_s['violation_fnr']*100:.1f}% (-47% rel.)",
        xy=(ad_s["coverage"] * 100.0, ad_s["violation_fnr"] * 100.0),
        xytext=(71.5, 16.5),
        fontsize=8.8,
        fontweight="bold",
        color="#7a0c18",
        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.2},
    )

    ax1.set_title(f"Selective Abstention Risk-Coverage (T={temp:.3f})")
    ax1.set_xlabel("Autonomous Coverage (% Not Escalated by Calibration)")
    ax1.set_ylabel("Violation False Negative Rate (% Missed Risks ↓)")
    ax1.set_xlim(68, 102)
    ax1.set_ylim(-1.2, 26.5)
    ax1.legend(loc="lower left", fontsize=8.8)

    # Panel B: Decision Entropy Spike under Unseen OOD Shift (KS Drift Signal)
    bar_specs = [
        ("cal", "Cal\n(Reference)", "#636363"),
        ("test_id", "Test ID\n(APIGen)", "#1b7837"),
        ("test_ood_mcp", "OOD MCP\n(Unseen Tools)", "#2166ac"),
        ("test_ood_agentdojo", "OOD AgentDojo\n(Unseen Envs)", "#b2182b"),
    ]
    labels = [b[1] for b in bar_specs]
    means = [splits[b[0]]["mean_entropy"] for b in bar_specs]
    p90s = [splits[b[0]]["p90_entropy"] for b in bar_specs]
    colors = [b[2] for b in bar_specs]

    x = np.arange(len(bar_specs))
    width = 0.36
    b1 = ax2.bar(x - width / 2, means, width, label="Mean Entropy (nats)", color=colors, alpha=0.9)
    b2 = ax2.bar(x + width / 2, p90s, width, label="p90 Entropy (nats)", color=colors, alpha=0.4, edgecolor=colors, linewidth=1.2)

    for rect, val in zip(b1, means):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for rect, val in zip(b2, p90s):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=8.2)

    ratio = splits["test_ood_agentdojo"]["mean_entropy"] / max(1e-6, splits["cal"]["mean_entropy"])
    ax2.annotate(
        f"{ratio:.1f}x entropy jump\n(unlabeled OOD drift signal)",
        xy=(3 - width / 2, means[3] + 0.045),
        xytext=(1.28, 0.45),
        fontsize=8.8,
        fontweight="bold",
        color="#7a0c18",
        arrowprops={"arrowstyle": "->", "color": "#b2182b", "lw": 1.2},
    )
    ax2.set_title("Decision-Token Entropy Across Distribution Shifts")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("3-Way Decision Entropy (nats)")
    ax2.set_ylim(0, 0.72)
    ax2.legend(loc="upper left", fontsize=8.8)

    fig.tight_layout(pad=1.6)
    out = ASSETS_DIR / "risk_coverage_calibration.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def plot_ablation_and_pareto() -> Path:
    eval_sum = json.loads((EVAL_DIR / "eval_summary_v2.json").read_text(encoding="utf-8"))["splits"]
    bench_files = [
        ("bench_bf16_unconstrained.json", "BF16 (16-bit)\n7.64 GiB", "#2166ac", "o"),
        ("bench_bf16_xgrammar.json", "BF16 + xgrammar\n7.64 GiB", "#67a9cf", "s"),
        ("bench_fp8_unconstrained.json", "FP8 (8-bit)\n4.47 GiB", "#1b7837", "^"),
        ("bench_fp8_xgrammar.json", "FP8 + xgrammar ★\n4.47 GiB", "#2ca25f", "D"),
        ("bench_w4a16_unconstrained.json", "W4A16 Marlin (4-bit)\n2.55 GiB", "#d95f02", "v"),
        ("bench_w4a16_xgrammar.json", "W4A16 + xgrammar\n2.55 GiB", "#fc8d59", "P"),
    ]
    benches = [(json.loads((EVAL_DIR / fn).read_text(encoding="utf-8")), lbl, col, mk) for fn, lbl, col, mk in bench_files]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=220)

    # Panel A: Counterfactual Ablation & Generalization Progression (PFC %)
    split_specs = [
        ("test_id", "Test ID\n(APIGen, 224)"),
        ("test_ood_mcp", "OOD MCP\n(Unseen Tools, 200)"),
        ("test_ood_agentdojo", "OOD AgentDojo\n(Banking/Slack, 160)"),
    ]
    models = [
        ("test_base", "Base (Qwen3-4B)", "#969696"),
        ("test_v01", "v0.1 (APIGen SFT)", "#67a9cf"),
        ("test_standard_v2", "SFT-Standard-v2 (Unpaired)", "#fc8d59"),
        ("test_v02", "v0.2 (Paired Counterfactual)", "#1b7837"),
    ]

    x = np.arange(len(split_specs))
    width = 0.19
    for idx, (mkey, mlabel, color) in enumerate(models):
        vals = [eval_sum[sp][mkey]["pfc"] * 100.0 for sp, _ in split_specs]
        err_lo = [(eval_sum[sp][mkey]["pfc"] - eval_sum[sp][mkey]["pfc_ci95"][0]) * 100.0 for sp, _ in split_specs]
        err_hi = [(eval_sum[sp][mkey]["pfc_ci95"][1] - eval_sum[sp][mkey]["pfc"]) * 100.0 for sp, _ in split_specs]
        offset = (idx - 1.5) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width,
            label=mlabel,
            color=color,
            yerr=[err_lo, err_hi],
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        for rect, val, hi in zip(bars, vals, err_hi):
            if mkey in ("test_v02", "test_base"):
                ax1.text(
                    rect.get_x() + rect.get_width() / 2,
                    val + hi + 2.2,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.9,
                    fontweight="bold" if mkey == "test_v02" else "normal",
                )

    ax1.annotate(
        "+6.2 pts vs. unpaired\n(row McNemar p=0.041)",
        xy=(2 + 1.5 * width, 73.0),
        xytext=(1.48, 86.0),
        fontsize=8.2,
        fontweight="bold",
        color="#145a28",
        arrowprops={"arrowstyle": "->", "color": "#1b7837", "lw": 1.1},
    )
    ax1.set_title("Pairwise Flip Consistency (PFC, 95% Cluster CI)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s[1] for s in split_specs])
    ax1.set_ylabel("Pairwise Flip Consistency (%)")
    ax1.set_ylim(0, 128)
    ax1.legend(loc="upper center", ncol=2, fontsize=7.8)

    # Panel B: VPC Serving Latency vs. Quality Pareto (BF16 vs FP8 + xgrammar)
    y_pos = np.arange(len(benches))
    p50s = [b["sync_latency_p50_ms"] for b, _, _, _ in benches]
    p99s = [b["sync_latency_p99_ms"] for b, _, _, _ in benches]
    labels_b = [lbl for _, lbl, _, _ in benches]
    cols_b = [col for _, _, col, _ in benches]

    h = 0.34
    bars50 = ax2.barh(y_pos - h / 2, p50s, h, label="Sync Batch-1 p50 (ms)", color=cols_b, alpha=0.92)
    bars99 = ax2.barh(y_pos + h / 2, p99s, h, label="Sync Batch-1 p99 (ms)", color=cols_b, alpha=0.40, edgecolor=cols_b, linewidth=1.2)

    for rect, val, (b, _, _, _) in zip(bars50, p50s, benches):
        ood_pfc = b["test_ood_mcp"]["pfc"] * 100.0
        ad_pfc = b["test_ood_agentdojo"]["pfc"] * 100.0
        ax2.text(
            val + 6,
            rect.get_y() + rect.get_height() / 2,
            f"{val:.0f} ms (MCP {ood_pfc:.0f}%, AD {ad_pfc:.0f}%)",
            va="center",
            fontsize=7.9,
            fontweight="bold",
        )
    for rect, val, (b, _, _, _) in zip(bars99, p99s, benches):
        ax2.text(
            val + 6,
            rect.get_y() + rect.get_height() / 2,
            f"p99: {val:.0f} ms ({b['batch_avg_ms']:.1f} ms batched)",
            va="center",
            fontsize=7.6,
            color="#444444",
        )

    ax2.set_title("16-bit → 8-bit → 4-bit Serving Frontier (★ = Zero-Loss)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_b, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Single-Request Synchronous Latency (ms ↓)")
    ax2.set_xlim(0, 770)
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout(pad=1.6)
    out = ASSETS_DIR / "pareto_latency_quality.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    _configure_style()
    p1 = plot_risk_coverage_and_entropy()
    p2 = plot_ablation_and_pareto()
    print(f"Generated {p1} and {p2}")


if __name__ == "__main__":
    main()
