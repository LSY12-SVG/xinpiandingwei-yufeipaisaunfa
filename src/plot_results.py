"""
TS-FlyAlign - Visualization Script
生成鲁棒性评估结果的可视化图表
"""

import cv2
import numpy as np
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt


def load_summary_data(summary_path):
    """加载汇总数据"""
    data = []
    with open(summary_path, 'r') as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 13:
                data.append({
                    'subset': parts[0],
                    'count': int(parts[1]),
                    'total': int(parts[2]),
                    'detection_rate': float(parts[3]),
                    'error_x_mean': float(parts[4]),
                    'error_x_std': float(parts[5]),
                    'error_x_p95': float(parts[6]),
                    'error_y_mean': float(parts[7]),
                    'error_y_std': float(parts[8]),
                    'error_y_p95': float(parts[9]),
                    'error_theta_mean': float(parts[10]),
                    'error_theta_std': float(parts[11]),
                    'error_pos_p95': float(parts[12])
                })
    return data


def plot_error_bar_chart(data, output_path):
    """生成位置误差柱状图"""
    subsets = [d['subset'] for d in data]
    error_x = [d['error_x_mean'] * 1000 for d in data]  # 转换为微米
    error_y = [d['error_y_mean'] * 1000 for d in data]
    error_x_std = [d['error_x_std'] * 1000 for d in data]
    error_y_std = [d['error_y_std'] * 1000 for d in data]

    x = np.arange(len(subsets))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, error_x, width, label='ΔX Error', color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, error_y, width, label='ΔY Error', color='coral', alpha=0.8)

    ax.set_xlabel('Perturbation Type', fontsize=12)
    ax.set_ylabel('Mean Absolute Error (μm)', fontsize=12)
    ax.set_title('Position Error by Perturbation Type (TS-FlyAlign)', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(subsets, fontsize=10)
    ax.legend()

    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

    ax.set_ylim(0, max(max(error_x), max(error_y)) * 1.2)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


def plot_detection_rate(data, output_path):
    """生成检测率柱状图"""
    subsets = [d['subset'] for d in data]
    detection_rates = [d['detection_rate'] for d in data]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['green' if r >= 98 else 'orange' if r >= 85 else 'red' for r in detection_rates]
    bars = ax.bar(subsets, detection_rates, color=colors, alpha=0.8)

    ax.set_xlabel('Perturbation Type', fontsize=12)
    ax.set_ylabel('Detection Rate (%)', fontsize=12)
    ax.set_title('Mark Detection Rate by Perturbation Type', fontsize=14)
    ax.set_ylim(0, 110)

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

    ax.axhline(y=98, color='green', linestyle='--', alpha=0.5, label='98% threshold')
    ax.axhline(y=85, color='orange', linestyle='--', alpha=0.5, label='85% threshold')
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


def plot_theta_error(data, output_path):
    """生成角度误差柱状图"""
    subsets = [d['subset'] for d in data]
    theta_errors = [d['error_theta_mean'] for d in data]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['steelblue' if e < 0.1 else 'coral' for e in theta_errors]
    bars = ax.bar(subsets, theta_errors, color=colors, alpha=0.8)

    ax.set_xlabel('Perturbation Type', fontsize=12)
    ax.set_ylabel('Angle Mean Absolute Error (°)', fontsize=12)
    ax.set_title('Angle Error by Perturbation Type', fontsize=14)

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}°',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    ax.axhline(y=0.1, color='red', linestyle='--', alpha=0.5, label='0.1° threshold')
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


def plot_p95_error(data, output_path):
    """生成P95位置误差柱状图"""
    subsets = [d['subset'] for d in data]
    p95_errors = [d['error_pos_p95'] * 1000 for d in data]  # 转换为微米

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['green' if e < 300 else 'orange' if e < 600 else 'red' for e in p95_errors]
    bars = ax.bar(subsets, p95_errors, color=colors, alpha=0.8)

    ax.set_xlabel('Perturbation Type', fontsize=12)
    ax.set_ylabel('P95 Position Error (μm)', fontsize=12)
    ax.set_title('P95 Position Error by Perturbation Type (TS-FlyAlign)', fontsize=14)

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    ax.axhline(y=300, color='green', linestyle='--', alpha=0.5, label='300μm threshold')
    ax.axhline(y=600, color='orange', linestyle='--', alpha=0.5, label='600μm threshold')
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path}")


def generate_summary_table_image(data, output_path):
    """生成汇总表格图片"""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('off')

    # 表格数据
    table_data = []
    headers = ['Subset', 'Detect Rate', 'ΔX MAE', 'ΔY MAE', 'Δθ MAE', 'P95 Pos Error']

    for d in data:
        table_data.append([
            d['subset'],
            f"{d['detection_rate']:.1f}%",
            f"{d['error_x_mean']*1000:.1f} μm",
            f"{d['error_y_mean']*1000:.1f} μm",
            f"{d['error_theta_mean']:.4f}°",
            f"{d['error_pos_p95']*1000:.1f} μm"
        ])

    # 创建表格
    table = ax.table(cellText=table_data, colLabels=headers, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # 设置表头样式
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(color='white', weight='bold')

    # 根据检测率设置行颜色
    for i, d in enumerate(data):
        if d['detection_rate'] < 85:
            for j in range(len(headers)):
                table[(i+1, j)].set_facecolor('#FF6B6B')
        elif d['detection_rate'] < 98:
            for j in range(len(headers)):
                table[(i+1, j)].set_facecolor('#FFA500')

    plt.title('TS-FlyAlign Robustness Evaluation Summary', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    summary_path = os.path.join(project_root, 'data', 'results', 'robustness_summary.csv')
    figures_dir = os.path.join(project_root, 'data', 'results', 'figures')
    os.makedirs(figures_dir, exist_ok=True)

    print(f"Loading data from: {summary_path}")
    data = load_summary_data(summary_path)

    # 生成图表
    plot_error_bar_chart(data, os.path.join(figures_dir, 'position_error_bar.png'))
    plot_detection_rate(data, os.path.join(figures_dir, 'detection_rate_bar.png'))
    plot_theta_error(data, os.path.join(figures_dir, 'theta_error_bar.png'))
    plot_p95_error(data, os.path.join(figures_dir, 'p95_error_bar.png'))
    generate_summary_table_image(data, os.path.join(figures_dir, 'summary_table.png'))

    print(f"\nAll figures saved to: {figures_dir}")


if __name__ == "__main__":
    main()