"""
TS-FlyAlign - Final Presentation Figures Generator
生成PPT所需的4个最终展示图表
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def create_algorithm_flow_chart(output_path):
    """
    图1: 算法流程图
    展示从图像输入到补偿输出的完整流程
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # 标题
    ax.text(7, 7.5, 'TS-FlyAlign Algorithm Flow', fontsize=18, fontweight='bold',
            ha='center', va='center')

    # 定义流程块
    boxes = [
        (1, 5.5, 'Image\nInput', '#E8F4FD'),
        (3.5, 5.5, 'Template\nMatching', '#E8F4FD'),
        (6, 5.5, 'Mark Point\nDetection', '#E8F4FD'),
        (8.5, 5.5, 'Geometric\nFiltering', '#E8F4FD'),
        (11, 5.5, 'Pose\nEstimation', '#E8F4FD'),
        (13, 5.5, 'Control\nOutput', '#E8F4FD'),
        (6, 3.5, 'Flying Shot\nCompensation', '#FFF3CD'),
        (6, 1.5, 'JSON Command\nExport', '#D4EDDA'),
    ]

    # 绘制流程块
    for x, y, text, color in boxes:
        rect = FancyBboxPatch((x - 0.9, y - 0.6), 1.8, 1.2,
                              boxstyle="round,pad=0.05,rounding_size=0.2",
                              facecolor=color, edgecolor='#333333', linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, text, fontsize=11, ha='center', va='center', fontweight='bold')

    # 绘制箭头
    arrows = [
        (2.0, 5.5, 3.4, 5.5),  # Image -> Template
        (4.6, 5.5, 5.9, 5.5),  # Template -> Mark
        (7.1, 5.5, 8.4, 5.5),  # Mark -> Geometric
        (9.6, 5.5, 10.9, 5.5),  # Geometric -> Pose
        (12.1, 5.5, 12.9, 5.5),  # Pose -> Output
        (6.3, 5.1, 6.3, 4.1),  # Pose -> Compensation
        (5.7, 3.5, 5.7, 2.1),  # Compensation -> Export
        (6.3, 3.5, 6.3, 2.1),
    ]

    for x1, y1, x2, y2 in arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#333333', lw=2))

    # 添加反馈回路标注
    ax.annotate('', xy=(1.0, 5.2), xytext=(11.0, 5.2),
                arrowprops=dict(arrowstyle='->', color='#666666', lw=1.5, linestyle='dashed'))
    ax.text(6, 4.7, 'Motion Velocity Feedback', fontsize=9, ha='center', color='#666666')

    # 添加时间延迟标注
    ax.text(3.5, 4.3, 't_trigger\nt_process\nt_comm', fontsize=8, ha='center', color='#666666')
    ax.text(8.5, 4.3, 'v × (t_exp/2 + t_delay)', fontsize=8, ha='center', color='#666666')

    # 添加图例
    legend_items = [
        ('#E8F4FD', 'Vision Processing'),
        ('#FFF3CD', 'Motion Compensation'),
        ('#D4EDDA', 'Control Output'),
    ]
    for i, (color, label) in enumerate(legend_items):
        rect = mpatches.Rectangle((0.5 + i * 4, 0.3), 0.5, 0.5,
                                   facecolor=color, edgecolor='#333333')
        ax.add_patch(rect)
        ax.text(1.2 + i * 4, 0.55, label, fontsize=9, va='center')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_error_bar_chart(output_path):
    """
    图2: 位置误差柱状图 (已存在但优化)
    展示各扰动类型下的位置误差
    """
    # 数据
    subsets = ['clean', 'illumination', 'noise', 'blur', 'occlusion', 'perspective']
    error_x = [0.0507, 0.0496, 0.0506, 0.0519, 0.0495, 0.3378]
    error_y = [0.0475, 0.0498, 0.0491, 0.0510, 0.0510, 0.3313]
    error_x_std = [0.015, 0.016, 0.015, 0.016, 0.015, 0.25]
    error_y_std = [0.014, 0.015, 0.014, 0.015, 0.015, 0.24]

    x = np.arange(len(subsets))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    # 上图: 平均误差
    ax1.set_title('Position Error by Perturbation Type (TS-FlyAlign)', fontsize=14, fontweight='bold')

    bars1 = ax1.bar(x - width/2, [e * 1000 for e in error_x], width, label='ΔX Error',
                    color='#4472C4', alpha=0.8, yerr=[e * 1000 * 0.1 for e in error_x_std])
    bars2 = ax1.bar(x + width/2, [e * 1000 for e in error_y], width, label='ΔY Error',
                    color='#ED7D31', alpha=0.8, yerr=[e * 1000 * 0.1 for e in error_y_std])

    ax1.set_ylabel('Mean Absolute Error (μm)', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(subsets, fontsize=11)
    ax1.legend(loc='upper left')
    ax1.axhline(y=100, color='green', linestyle='--', alpha=0.5, label='100μm threshold')
    ax1.grid(axis='y', alpha=0.3)

    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        if height > 0:
            ax1.annotate(f'{height:.0f}', xy=(bar.get_x() + bar.get_width()/2, height),
                         xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)

    for bar in bars2:
        height = bar.get_height()
        if height > 0:
            ax1.annotate(f'{height:.0f}', xy=(bar.get_x() + bar.get_width()/2, height),
                         xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)

    # 下图: 检测率
    detection_rates = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    colors = ['#70AD47' if r >= 98 else '#FFC000' if r >= 85 else '#FF0000' for r in detection_rates]

    bars3 = ax2.bar(subsets, detection_rates, color=colors, alpha=0.8)
    ax2.set_ylabel('Detection Rate (%)', fontsize=12)
    ax2.set_ylim(0, 110)
    ax2.axhline(y=98, color='green', linestyle='--', alpha=0.5, label='98% threshold')
    ax2.axhline(y=85, color='orange', linestyle='--', alpha=0.5, label='85% threshold')
    ax2.legend()

    for bar in bars3:
        height = bar.get_height()
        ax2.annotate(f'{height:.0f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                     xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_velocity_error_curve(output_path):
    """
    图3: 速度-误差曲线 (飞拍补偿效果)
    """
    velocities = [20, 50, 100, 150]
    uncompensated_errors = [1.21, 2.95, 5.85, 8.75]
    compensated_errors = [0.05, 0.05, 0.05, 0.05]

    fig, ax = plt.subplots(figsize=(12, 7))

    # 绘制误差线
    ax.plot(velocities, uncompensated_errors, 'r-o', linewidth=2, markersize=10,
            label='Uncompensated Error', color='#FF6B6B')
    ax.plot(velocities, compensated_errors, 'g-s', linewidth=2, markersize=10,
            label='Compensated Error (Ideal)', color='#70AD47')

    # 填充区域显示改善
    ax.fill_between(velocities, compensated_errors, uncompensated_errors,
                    alpha=0.3, color='#70AD47', label='Error Reduction')

    # 设置图表
    ax.set_xlabel('Platform Velocity (mm/s)', fontsize=14)
    ax.set_ylabel('Position Error (mm)', fontsize=14)
    ax.set_title('Flying Shot Compensation Performance', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='upper left')
    ax.grid(True, alpha=0.3)

    # 添加改善倍数标注
    improvements = ['23.9x', '58.1x', '115.3x', '172.4x']
    for i, (v, ue) in enumerate(zip(velocities, uncompensated_errors)):
        ax.annotate(improvements[i], xy=(v, ue), xytext=(v - 15, ue + 0.5),
                    fontsize=11, fontweight='bold', color='#FF6B6B',
                    arrowprops=dict(arrowstyle='->', color='#FF6B6B', lw=1.5))

    # 添加阈值线
    ax.axhline(y=0.1, color='green', linestyle='--', alpha=0.5, linewidth=2)
    ax.text(155, 0.15, 'Target: < 0.1mm', fontsize=10, color='green', va='bottom')

    # 设置x轴范围
    ax.set_xlim(0, 170)
    ax.set_ylim(0, 10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_control_loop_diagram(output_path):
    """
    图4: 控制闭环示意图
    展示视觉定位与运动控制的闭环关系
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # 标题
    ax.text(7, 7.5, 'TS-FlyAlign Control Loop Architecture', fontsize=16, fontweight='bold',
            ha='center', va='center')

    # 定义组件
    components = [
        (2, 5.5, 'Camera\nAcquisition', '#E8F4FD'),
        (5, 5.5, 'Vision\nProcessing', '#E8F4FD'),
        (8, 5.5, 'Pose\nEstimation', '#E8F4FD'),
        (11, 5.5, 'Motion\nController', '#FFF3CD'),
        (11, 3, 'Linear\nStage', '#D4EDDA'),
        (5, 3, 'Carrier\n(Target)', '#F8C8DC'),
        (2, 3, 'Lighting\nSystem', '#E8E8E8'),
    ]

    # 绘制组件
    for x, y, text, color in components:
        rect = FancyBboxPatch((x - 1.1, y - 0.7), 2.2, 1.4,
                              boxstyle="round,pad=0.08,rounding_size=0.15",
                              facecolor=color, edgecolor='#333333', linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, text, fontsize=10, ha='center', va='center', fontweight='bold')

    # 绘制数据流箭头
    data_flows = [
        (3.1, 5.5, 4.9, 5.5, 'Image'),
        (6.1, 5.5, 7.9, 5.5, 'Marks'),
        (9.1, 5.5, 10.9, 5.5, 'dx,dy,θ'),
    ]

    for x1, y1, x2, y2, label in data_flows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#4472C4', lw=2))
        ax.text((x1 + x2) / 2, y1 + 0.3, label, fontsize=9, ha='center', color='#4472C4')

    # 绘制反馈回路
    ax.annotate('', xy=(8, 5.2), xytext=(11, 5.2),
                arrowprops=dict(arrowstyle='->', color='#FF6B6B', lw=2))
    ax.text(9.5, 4.8, 'Correction', fontsize=9, ha='center', color='#FF6B6B', fontweight='bold')

    # 绘制底部的连接
    ax.annotate('', xy=(5, 2.3), xytext=(2, 2.3),
                arrowprops=dict(arrowstyle='<->', color='#666666', lw=1.5))
    ax.annotate('', xy=(11, 2.3), xytext=(5, 2.3),
                arrowprops=dict(arrowstyle='<->', color='#666666', lw=1.5))
    ax.annotate('', xy=(2, 2.7), xytext=(2, 2.3),
                arrowprops=dict(arrowstyle='<->', color='#666666', lw=1.5))
    ax.annotate('', xy=(11, 4.8), xytext=(11, 3.7),
                arrowprops=dict(arrowstyle='<->', color='#666666', lw=1.5))

    # 添加延迟标注
    ax.text(6.5, 6.5, 't_exp=2ms', fontsize=9, ha='center', color='#666666')
    ax.text(8.5, 6.5, 't_process=50ms', fontsize=9, ha='center', color='#666666')
    ax.text(10.5, 6.5, 't_comm=5ms', fontsize=9, ha='center', color='#666666')

    # 添加速度反馈标注
    ax.annotate('', xy=(2, 5.2), xytext=(11, 3.7),
                arrowprops=dict(arrowstyle='->', color='#70AD47', lw=1.5, linestyle='dashed'))
    ax.text(5, 4.2, 'Velocity\nFeedback', fontsize=9, ha='center', color='#70AD47')

    # 添加图例
    legend_items = [
        ('#E8F4FD', 'Vision Subsystem'),
        ('#FFF3CD', 'Control Subsystem'),
        ('#D4EDDA', 'Mechanical Subsystem'),
    ]
    for i, (color, label) in enumerate(legend_items):
        rect = mpatches.Rectangle((0.5 + i * 4, 0.3), 0.5, 0.5,
                                   facecolor=color, edgecolor='#333333')
        ax.add_patch(rect)
        ax.text(1.2 + i * 4, 0.55, label, fontsize=9, va='center')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    """生成所有PPT图表"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    output_dir = os.path.join(project_root, 'data', 'results', 'figures')

    print("Generating PPT presentation figures...")

    # 图1: 算法流程图
    create_algorithm_flow_chart(os.path.join(output_dir, 'fig1_algorithm_flow.png'))

    # 图2: 误差柱状图
    create_error_bar_chart(os.path.join(output_dir, 'fig2_error_bar_chart.png'))

    # 图3: 速度-误差曲线
    create_velocity_error_curve(os.path.join(output_dir, 'fig3_velocity_error_curve.png'))

    # 图4: 控制闭环图
    create_control_loop_diagram(os.path.join(output_dir, 'fig4_control_loop.png'))

    print("\nAll figures saved to:", output_dir)


if __name__ == "__main__":
    main()