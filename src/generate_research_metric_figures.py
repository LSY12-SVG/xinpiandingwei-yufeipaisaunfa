"""
Generate publication-style metric figures from the current TS-FlyAlign results.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
OUTPUT_DIR = RESULTS_DIR / "research_figures"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#25364D",
            "axes.linewidth": 1.1,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linestyle": "--",
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "savefig.dpi": 300,
        }
    )


PALETTE = {
    "blue": "#1f4e79",
    "cyan": "#2a9d8f",
    "orange": "#f4a261",
    "red": "#d62828",
    "green": "#2b9348",
    "gold": "#e9c46a",
    "slate": "#5c677d",
    "light": "#d9e4f5",
}


def save_figure(fig: plt.Figure, name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / f"{name}.png"
    pdf_path = OUTPUT_DIR / f"{name}.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


def add_confidence_ellipse(ax: plt.Axes, x: np.ndarray, y: np.ndarray, n_std: float = 2.0) -> None:
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(vals)
    ellipse = Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=width,
        height=height,
        angle=angle,
        facecolor=PALETTE["light"],
        edgecolor=PALETTE["blue"],
        linewidth=1.8,
        alpha=0.45,
    )
    ax.add_patch(ellipse)


def plot_static_pose_distribution() -> None:
    df = pd.read_csv(RESULTS_DIR / "evaluation_results.csv")
    x_um = df["error_x_mm"].to_numpy() * 1000.0
    y_um = df["error_y_mm"].to_numpy() * 1000.0
    radial_um = np.sqrt(x_um**2 + y_um**2)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)

    ax = axes[0]
    scatter = ax.scatter(
        x_um,
        y_um,
        c=radial_um,
        cmap="viridis",
        s=22,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.25,
    )
    add_confidence_ellipse(ax, x_um, y_um, n_std=2.0)
    ax.axhline(0, color="#6b7280", linewidth=0.8)
    ax.axvline(0, color="#6b7280", linewidth=0.8)
    ax.set_title("静态位姿误差分布")
    ax.set_xlabel("ΔX 误差 (μm)")
    ax.set_ylabel("ΔY 误差 (μm)")
    ax.text(
        0.03,
        0.97,
        f"MAE: {np.mean(np.abs(x_um)):.2f} / {np.mean(np.abs(y_um)):.2f} μm\n"
        f"P95 径向误差: {np.percentile(radial_um, 95):.2f} μm",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1"),
    )
    cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("径向误差 (μm)")

    ax = axes[1]
    ax.hist(radial_um, bins=18, color=PALETTE["blue"], alpha=0.88, edgecolor="white")
    ax.axvline(np.mean(radial_um), color=PALETTE["orange"], linewidth=2, label=f"均值 {np.mean(radial_um):.2f} μm")
    ax.axvline(np.percentile(radial_um, 95), color=PALETTE["red"], linewidth=2, linestyle="--",
               label=f"P95 {np.percentile(radial_um, 95):.2f} μm")
    ax.set_title("径向误差统计")
    ax.set_xlabel("径向误差 (μm)")
    ax.set_ylabel("样本数")
    ax.legend(frameon=True)

    fig.suptitle("TS-FlyAlign 静态刚体精度评估", fontsize=16, fontweight="bold")
    save_figure(fig, "fig_static_pose_distribution")


def plot_robustness_overview() -> None:
    df = pd.read_csv(RESULTS_DIR / "robustness_summary.csv")
    rigid_df = df[df["subset"] != "perspective"].copy()
    rigid_df["pos_mae_um"] = np.sqrt(rigid_df["pose_error_x_mean_mm"] ** 2 + rigid_df["pose_error_y_mean_mm"] ** 2) * 1000.0
    rigid_df["p95_um"] = rigid_df["pose_error_pos_p95_mm"] * 1000.0
    rigid_df["theta_mdeg"] = rigid_df["pose_error_theta_mean_deg"] * 1000.0

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2), constrained_layout=True)
    labels = rigid_df["subset"].tolist()
    x = np.arange(len(labels))

    ax = axes[0, 0]
    ax.bar(x, rigid_df["pos_mae_um"], color=PALETTE["blue"], alpha=0.9)
    ax.plot(x, rigid_df["p95_um"], color=PALETTE["red"], marker="o", linewidth=2, label="P95 位置误差")
    ax.set_xticks(x, labels)
    ax.set_ylabel("误差 (μm)")
    ax.set_title("刚体子集位置误差")
    ax.legend()

    ax = axes[0, 1]
    ax.bar(x, rigid_df["theta_mdeg"], color=PALETTE["cyan"], alpha=0.9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("角度误差 (mdeg)")
    ax.set_title("角度估计误差")

    ax = axes[1, 0]
    ax.bar(x, rigid_df["quality_score_mean"], color=PALETTE["gold"], alpha=0.95)
    ax.axhline(0.955, color=PALETTE["red"], linestyle="--", linewidth=1.8, label="calibrated execute 阈值")
    ax.axhline(0.65, color=PALETTE["slate"], linestyle=":", linewidth=1.6, label="recapture 阈值")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("Q 分数")
    ax.set_title("质量评分分布")
    ax.legend()

    ax = axes[1, 1]
    subsets = df["subset"].tolist()
    reproj = []
    for _, row in df.iterrows():
        if pd.notna(row["mark_reprojection_mean_px"]):
            reproj.append(row["mark_reprojection_mean_px"])
        else:
            reproj.append(row["non_rigid_mark_reprojection_mean_px"])
    colors = [PALETTE["blue"] if s != "perspective" else PALETTE["orange"] for s in subsets]
    ax.bar(np.arange(len(subsets)), reproj, color=colors, alpha=0.9)
    ax.set_xticks(np.arange(len(subsets)), subsets)
    ax.set_ylabel("重投影误差 (px)")
    ax.set_title("Mark 重投影误差")
    ax.text(0.03, 0.95, "perspective 按非刚体口径统计", transform=ax.transAxes, va="top", fontsize=9)

    fig.suptitle("TS-FlyAlign 鲁棒性总览", fontsize=16, fontweight="bold")
    save_figure(fig, "fig_robustness_overview")


def plot_decision_pareto() -> None:
    df = pd.read_csv(RESULTS_DIR / "decision_threshold_pareto.csv")
    baseline = df[df["is_baseline"] == 1].iloc[0]
    recommended = df[df["is_recommended"] == 1].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)

    ax = axes[0]
    scatter = ax.scatter(
        df["normal_execute_rate"],
        df["anomaly_block_rate"],
        c=df["unsafe_execute_count"],
        cmap="viridis_r",
        s=34,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.35,
    )
    ax.scatter([baseline["normal_execute_rate"]], [baseline["anomaly_block_rate"]],
               color=PALETTE["orange"], s=120, marker="D", label="baseline")
    ax.scatter([recommended["normal_execute_rate"]], [recommended["anomaly_block_rate"]],
               color=PALETTE["red"], s=140, marker="*", label="recommended")
    ax.annotate("baseline\n0.85 / 0.65",
                (baseline["normal_execute_rate"], baseline["anomaly_block_rate"]),
                xytext=(8, -18), textcoords="offset points", fontsize=9)
    ax.annotate("recommended\n0.955 / 0.65",
                (recommended["normal_execute_rate"], recommended["anomaly_block_rate"]),
                xytext=(10, 8), textcoords="offset points", fontsize=9)
    ax.set_xlabel("正常样本执行率 (%)")
    ax.set_ylabel("异常阻断率 (%)")
    ax.set_title("阈值 Pareto 前沿")
    ax.legend(frameon=True)
    cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("异常误执行数")

    summary = pd.read_csv(RESULTS_DIR / "decision_quality_summary.csv")
    ax = axes[1]
    policies = summary["policy"].tolist()
    unsafe = summary["unsafe_execute_count"].to_numpy()
    normal_exec = summary["normal_execute_rate"].to_numpy()
    anomaly_block = summary["anomaly_block_rate"].to_numpy()
    x = np.arange(len(policies))
    width = 0.26
    ax.bar(x - width, normal_exec, width, label="正常执行率", color=PALETTE["blue"])
    ax.bar(x, anomaly_block, width, label="异常阻断率", color=PALETTE["green"])
    ax.bar(x + width, unsafe, width, label="异常误执行数", color=PALETTE["red"])
    ax.set_xticks(x, policies)
    ax.set_title("baseline vs calibrated 决策表现")
    ax.set_ylabel("指标值")
    ax.legend()

    fig.suptitle("安全阈值标定结果", fontsize=16, fontweight="bold")
    save_figure(fig, "fig_decision_pareto")


def plot_q_ablation() -> None:
    auc_df = pd.read_csv(RESULTS_DIR / "q_score_ablation.csv")
    thr_df = pd.read_csv(RESULTS_DIR / "q_score_threshold_ablation.csv")
    merged = auc_df.merge(thr_df[["variant", "best_execute_threshold", "normal_execute_rate_at_zero_unsafe"]],
                          on="variant", how="left")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), constrained_layout=True)

    ax = axes[0]
    order = np.arange(len(merged))
    ax.barh(order, merged["normal_vs_all_anomaly_auc"], color=PALETTE["cyan"], alpha=0.9, label="normal vs all anomaly AUC")
    ax.barh(order, merged["normal_vs_mark_damage_auc"], color=PALETTE["orange"], alpha=0.7, label="normal vs mark-damage AUC")
    ax.set_yticks(order, merged["label"])
    ax.set_xlim(0.45, 1.02)
    ax.set_xlabel("AUC")
    ax.set_title("Q 评分判别能力消融")
    ax.legend()

    ax = axes[1]
    ax.barh(order, merged["normal_execute_rate_at_zero_unsafe"], color=PALETTE["blue"], alpha=0.9)
    for idx, (_, row) in enumerate(merged.iterrows()):
        ax.text(row["normal_execute_rate_at_zero_unsafe"] + 1.2, idx,
                f"thr={row['best_execute_threshold']:.3f}", va="center", fontsize=9)
    ax.set_yticks(order, merged["label"])
    ax.set_xlabel("零误执行约束下正常执行率 (%)")
    ax.set_title("零误执行约束下的可用性")

    fig.suptitle("质量评分设计消融", fontsize=16, fontweight="bold")
    save_figure(fig, "fig_q_ablation")


def plot_runtime_and_closed_loop() -> None:
    runtime_df = pd.read_csv(RESULTS_DIR / "runtime_breakdown.csv")
    bench_df = pd.read_csv(RESULTS_DIR / "runtime_benchmark.csv")
    with open(RESULTS_DIR / "control_loop_demo" / "control_loop_policy_comparison.json", "r", encoding="utf-8") as f:
        control = json.load(f)

    summary = pd.read_csv(RESULTS_DIR / "decision_quality_summary.csv")
    calibrated = summary.loc[summary["policy"] == "calibrated"].iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.6), constrained_layout=True)

    ax = axes[0]
    stages = runtime_df["stage"].tolist()
    shares = runtime_df["share_percent"].to_numpy()
    means = runtime_df["mean_ms_per_frame"].to_numpy()
    y = np.arange(len(stages))
    ax.barh(y, shares, color=PALETTE["blue"], alpha=0.9)
    for idx, (share, mean) in enumerate(zip(shares, means)):
        ax.text(share + 0.6, idx, f"{mean:.3f} ms", va="center", fontsize=9)
    ax.set_yticks(y, stages)
    ax.set_xlabel("耗时占比 (%)")
    ax.set_title("端到端运行时分解")
    e2e = bench_df.loc[bench_df["module"] == "end_to_end"].iloc[0]
    ax.text(
        0.98,
        0.06,
        f"End-to-end: {e2e['mean_ms_per_frame']:.2f} ms/frame\nP95: {e2e['p95_ms_per_frame']:.2f} ms",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1"),
    )

    ax = axes[1]
    before = control["baseline"]["executed_error_before_mean_mm"]
    after = control["baseline"]["executed_error_after_mean_mm"]
    x = np.arange(2)
    ax.bar(x, [before, after], color=[PALETTE["orange"], PALETTE["green"]], alpha=0.9, width=0.55)
    ax.set_xticks(x, ["补偿前", "补偿后"])
    ax.set_ylabel("残差 (mm)")
    ax.set_title("baseline 闭环补偿收益")
    ax.set_yscale("log")
    ax.text(
        0.5,
        0.94,
        f"执行样本: {control['baseline']['executed_count']}\n改善: {control['baseline']['executed_improvement_percent']:.2f}%",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#cbd5e1"),
    )

    ax = axes[2]
    metrics = [
        calibrated["anomaly_block_rate"],
        calibrated["normal_execute_rate"],
        calibrated["unsafe_execute_count"],
    ]
    labels = ["异常阻断率", "正常执行率", "误执行数"]
    colors = [PALETTE["green"], PALETTE["blue"], PALETTE["red"]]
    bars = ax.bar(labels, metrics, color=colors, alpha=0.9)
    ax.set_title("calibrated 安全阻断表现")
    ax.set_ylabel("指标值")
    for bar, metric, label in zip(bars, metrics, labels):
        suffix = "%" if label != "误执行数" else ""
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{metric:.3g}{suffix}",
                ha="center", fontsize=9)
    ax.text(
        0.5,
        0.94,
        "不执行补偿不是失败，而是安全优先策略",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#cbd5e1"),
    )

    fig.suptitle("实时性与闭环表现", fontsize=16, fontweight="bold")
    save_figure(fig, "fig_runtime_closed_loop")


def plot_flying_shot_tradeoff() -> None:
    df = pd.read_csv(RESULTS_DIR / "flying_shot_results.csv")
    velocity = df["velocity"].to_numpy()
    uncomp = df["uncompensated_error_mm"].to_numpy()
    comp_mean = df["compensated_mean_mm"].to_numpy()
    comp_p95 = df["compensated_p95_mm"].to_numpy()
    ratio = df["improvement_ratio"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), constrained_layout=True)

    ax = axes[0]
    ax.plot(velocity, uncomp, color=PALETTE["red"], marker="o", linewidth=2.2, label="未补偿")
    ax.plot(velocity, comp_mean, color=PALETTE["green"], marker="s", linewidth=2.2, label="补偿后均值")
    ax.fill_between(velocity, comp_mean, comp_p95, color=PALETTE["green"], alpha=0.18, label="补偿后 P95 区间")
    ax.set_xlabel("平台速度 (mm/s)")
    ax.set_ylabel("位置误差 (mm)")
    ax.set_title("飞拍补偿效果")
    ax.legend()

    ax = axes[1]
    ax.bar([str(v) for v in velocity], ratio, color=PALETTE["blue"], alpha=0.88)
    for idx, val in enumerate(ratio):
        ax.text(idx, val + 0.8, f"{val:.1f}×", ha="center", fontsize=9)
    ax.set_xlabel("平台速度 (mm/s)")
    ax.set_ylabel("改善倍率")
    ax.set_title("速度提升下的收益保持性")

    fig.suptitle("动态飞拍补偿指标", fontsize=16, fontweight="bold")
    save_figure(fig, "fig_flying_shot_tradeoff")


def main() -> None:
    setup_style()
    plot_static_pose_distribution()
    plot_robustness_overview()
    plot_decision_pareto()
    plot_q_ablation()
    plot_runtime_and_closed_loop()
    plot_flying_shot_tradeoff()


if __name__ == "__main__":
    main()
