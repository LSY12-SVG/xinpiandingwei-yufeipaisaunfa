"""
TS-FlyAlign - Beautiful Results Visualization
Generate high-quality result figures for PPT presentation
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.gridspec import GridSpec

# 设置全局样式
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = '#F8F9FA'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 颜色方案
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72',
    'accent1': '#F18F01',
    'accent2': '#C73E1D',
    'success': '#3A8C5C',
    'warning': '#F4A261',
    'error': '#E63946',
    'gray': '#6C757D',
    'light_gray': '#ADB5BD',
}


def load_csv_data(filepath):
    """Load CSV data"""
    data = []
    with open(filepath, 'r') as f:
        headers = f.readline().strip().split(',')
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= len(headers):
                row = {}
                for i, h in enumerate(headers):
                    try:
                        row[h] = float(parts[i]) if i > 0 else parts[i]
                    except:
                        row[h] = parts[i]
                data.append(row)
    return headers, data


def create_performance_dashboard(output_path):
    """Generate comprehensive performance dashboard"""
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.3)

    fig.suptitle('TS-FlyAlign Performance Assessment', fontsize=20, fontweight='bold', y=0.98)

    # === Top-left: Velocity vs Error curve ===
    ax1 = fig.add_subplot(gs[0, :2])

    velocities = [20, 50, 100, 150]
    uncomp_err = [1.21, 2.95, 5.85, 8.75]
    comp_err = [0.0507, 0.0507, 0.0507, 0.0507]

    ax1.fill_between(velocities, comp_err, uncomp_err, alpha=0.25, color=COLORS['success'])
    ax1.plot(velocities, uncomp_err, 'o-', linewidth=2.5, markersize=10,
             color=COLORS['error'], label='Uncompensated')
    ax1.plot(velocities, comp_err, 's-', linewidth=2.5, markersize=10,
             color=COLORS['success'], label='Compensated')

    for i, (v, ue) in enumerate(zip(velocities, uncomp_err)):
        improvement = ue / comp_err[i]
        ax1.annotate(f'{improvement:.0f}x', xy=(v, ue), xytext=(v-12, ue-0.3),
                    fontsize=10, fontweight='bold', color=COLORS['success'],
                    arrowprops=dict(arrowstyle='->', color=COLORS['success'], lw=1.5))

    ax1.set_xlabel('Platform Velocity (mm/s)', fontsize=12)
    ax1.set_ylabel('Position Error (mm)', fontsize=12)
    ax1.set_title('Flying Shot Compensation Effect', fontsize=14, fontweight='bold', pad=10)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.set_xlim(0, 170)
    ax1.set_ylim(0, 10)
    ax1.axhline(y=0.1, color=COLORS['success'], linestyle='--', alpha=0.7, linewidth=1.5)
    ax1.text(155, 0.15, 'Target: <0.1mm', fontsize=9, color=COLORS['success'])

    # === Top-right: Robustness radar chart ===
    ax2 = fig.add_subplot(gs[0, 2:], polar=True)

    categories = ['Clean', 'Illumination', 'Noise', 'Blur', 'Occlusion', 'Perspective']
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    detection_rates = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    detection_rates += detection_rates[:1]

    ax2.plot(angles, detection_rates, 'o-', linewidth=2, color=COLORS['primary'])
    ax2.fill(angles, detection_rates, alpha=0.25, color=COLORS['primary'])
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(categories, fontsize=9)
    ax2.set_ylim(0, 110)
    ax2.set_title('Detection Rate (%)', fontsize=14, fontweight='bold', pad=20)

    # === Middle-left: Position error bar chart ===
    ax3 = fig.add_subplot(gs[1, :2])

    subsets = ['Clean', 'Illum.', 'Noise', 'Blur', 'Occl.', 'Persp.']
    error_x = [50.7, 49.6, 50.6, 51.9, 49.5, 337.8]
    error_y = [47.5, 49.8, 49.1, 51.0, 51.0, 331.3]

    x = np.arange(len(subsets))
    width = 0.35

    bars1 = ax3.bar(x - width/2, error_x, width, label='DX', color=COLORS['primary'], alpha=0.85)
    bars2 = ax3.bar(x + width/2, error_y, width, label='DY', color=COLORS['accent1'], alpha=0.85)

    ax3.set_xlabel('Perturbation Type', fontsize=12)
    ax3.set_ylabel('Mean Absolute Error (um)', fontsize=12)
    ax3.set_title('Position Error by Perturbation Type', fontsize=14, fontweight='bold', pad=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels(subsets, fontsize=10)
    ax3.legend(loc='upper left', fontsize=10)
    ax3.set_ylim(0, 400)

    for bar in bars1:
        if bar.get_height() > 0:
            ax3.annotate(f'{bar.get_height():.0f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                         xytext=(0, 3), textcoords="offset points", ha='center', fontsize=8)
    for bar in bars2:
        if bar.get_height() > 0:
            ax3.annotate(f'{bar.get_height():.0f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                         xytext=(0, 3), textcoords="offset points", ha='center', fontsize=8)

    # === Middle-right: Key metrics dashboard ===
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis('off')

    metrics = [
        ('Detection Rate', '100%', COLORS['success']),
        ('P95 Position Error', '100um', COLORS['success']),
        ('Angle Error', '0.019deg', COLORS['success']),
        ('Max Compensation', '172x', COLORS['primary']),
    ]

    for i, (name, value, color) in enumerate(metrics):
        ax4.add_patch(FancyBboxPatch((0.05, 0.75-i*0.22), 0.9, 0.18,
                                     boxstyle="round,pad=0.02,rounding_size=0.05",
                                     facecolor=color, alpha=0.15, edgecolor=color, linewidth=2))
        ax4.text(0.5, 0.84-i*0.22, name, fontsize=11, ha='center', va='center', color=color)
        ax4.text(0.5, 0.75-i*0.22, value, fontsize=16, ha='center', va='center',
                fontweight='bold', color=color)

    ax4.set_title('Key Performance Metrics', fontsize=14, fontweight='bold', pad=10)

    # === Bottom-right: Electronic component registration ===
    ax5 = fig.add_subplot(gs[1, 3])
    ax5.axis('off')

    inlier_ratios = [0.5182, 0.4272, 0.3375, 0.4224, 0.5882, 0.5208, 0.4899, 0.4831,
                     0.4362, 0.5180, 0.5200, 0.3841, 0.4804, 0.5688, 0.4074, 0.4000]
    mean_ir = np.mean(inlier_ratios)

    ax5.text(0.5, 0.85, 'Electronic Registration', fontsize=14, fontweight='bold', ha='center', va='center')
    ax5.text(0.5, 0.65, f'Mean Inlier Ratio: {mean_ir:.1%}', fontsize=20, ha='center', va='center',
            fontweight='bold', color=COLORS['primary'])
    ax5.text(0.5, 0.45, f'Samples: {len(inlier_ratios)}', fontsize=12, ha='center', va='center',
            color=COLORS['gray'])
    ax5.text(0.5, 0.25, f'Range: {min(inlier_ratios):.1%} - {max(inlier_ratios):.1%}',
            fontsize=11, ha='center', va='center', color=COLORS['gray'])

    # === Bottom: Error scatter plot ===
    ax6 = fig.add_subplot(gs[2, :])

    eval_data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'results', 'evaluation_results.csv')
    eval_data_path = os.path.abspath(eval_data_path)
    _, eval_data = load_csv_data(eval_data_path)

    error_x = [d['error_x'] * 1000 for d in eval_data[:50]]
    error_y = [d['error_y'] * 1000 for d in eval_data[:50]]

    scatter = ax6.scatter(error_x, error_y, c=range(len(error_x)), cmap='viridis',
                         alpha=0.7, s=60, edgecolors='white', linewidth=0.5)

    mean_x, mean_y = np.mean(error_x), np.mean(error_y)
    std_x, std_y = np.std(error_x), np.std(error_y)

    circle = plt.Circle((mean_x, mean_y), np.sqrt(std_x**2 + std_y**2) * 2,
                        fill=False, color=COLORS['error'], linewidth=2, linestyle='--')
    ax6.add_patch(circle)
    ax6.annotate(f'2-sigma Circle', xy=(mean_x + 15, mean_y + 15), fontsize=10,
                color=COLORS['error'], fontweight='bold')

    ax6.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax6.axvline(x=0, color='gray', linestyle='-', alpha=0.3)
    ax6.set_xlabel('DX Error (um)', fontsize=12)
    ax6.set_ylabel('DY Error (um)', fontsize=12)
    ax6.set_title('Prediction Error Distribution (First 50 Samples)', fontsize=14, fontweight='bold', pad=10)
    ax6.set_xlim(-20, 100)
    ax6.set_ylim(-20, 100)

    cbar = plt.colorbar(scatter, ax=ax6, shrink=0.6)
    cbar.set_label('Sample Index', fontsize=10)

    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_flying_shot_comparison(output_path):
    """Generate flying shot compensation comparison chart"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    fig.suptitle('Flying Shot Motion Compensation Comparison', fontsize=18, fontweight='bold', y=1.02)

    ax1 = axes[0]

    velocities = [20, 50, 100, 150]
    uncomp = [1.21, 2.95, 5.85, 8.75]
    comp = [0.0507, 0.0507, 0.0507, 0.0507]

    x = np.arange(len(velocities))
    width = 0.35

    bars1 = ax1.bar(x - width/2, uncomp, width, label='Uncompensated', color=COLORS['error'], alpha=0.85)
    bars2 = ax1.bar(x + width/2, comp, width, label='Compensated', color=COLORS['success'], alpha=0.85)

    ax1.set_xlabel('Platform Velocity (mm/s)', fontsize=13)
    ax1.set_ylabel('Position Error (mm)', fontsize=13)
    ax1.set_title('Position Error Comparison', fontsize=15, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(v) for v in velocities], fontsize=12)
    ax1.legend(fontsize=11)
    ax1.set_ylim(0, 10)

    for bar in bars1:
        ax1.annotate(f'{bar.get_height():.2f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10)
    for bar in bars2:
        ax1.annotate(f'{bar.get_height():.2f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=10)

    ax2 = axes[1]

    improvements = [23.9, 58.1, 115.3, 172.4]
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(velocities)))

    bars = ax2.bar([str(v) for v in velocities], improvements, color=colors, alpha=0.9, edgecolor='white', linewidth=2)

    ax2.set_xlabel('Platform Velocity (mm/s)', fontsize=13)
    ax2.set_ylabel('Error Reduction Ratio', fontsize=13)
    ax2.set_title('Compensation Improvement Factor', fontsize=15, fontweight='bold')

    for bar, imp in zip(bars, improvements):
        ax2.annotate(f'{imp:.1f}x', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points", ha='center', fontsize=12, fontweight='bold')

    ax2.set_ylim(0, 200)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_robustness_heatmaps(output_path):
    """Generate robustness heatmaps"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    fig.suptitle('TS-FlyAlign Robustness Analysis Heatmaps', fontsize=20, fontweight='bold', y=0.98)

    subsets = ['Clean', 'Illumination', 'Noise', 'Blur', 'Occlusion', 'Perspective']
    metrics = ['DX MAE', 'DY MAE', 'D-Theta MAE', 'P95 Error']

    data = np.array([
        [50.7, 49.6, 50.6, 51.9, 49.5, 337.8],
        [47.5, 49.8, 49.1, 51.0, 51.0, 331.3],
        [0.019, 0.019, 0.020, 0.019, 0.020, 0.386],
        [100.2, 100.3, 97.8, 98.8, 107.6, 1134.4],
    ])

    for idx, (ax, metric, row) in enumerate(zip(axes.flat, metrics, data)):
        im = ax.imshow([row], cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)

        ax.set_xticks(range(len(subsets)))
        ax.set_xticklabels(subsets, fontsize=10, rotation=30, ha='right')
        ax.set_yticks([])
        ax.set_title(metric, fontsize=14, fontweight='bold', pad=10)

        for j, val in enumerate(row):
            ax.text(j, 0, f'{val:.2f}' if idx == 2 else f'{val:.1f}',
                          ha='center', va='center', fontsize=10,
                          color='white' if row[j] > np.mean(row) else 'black')

    cbar = fig.colorbar(im, ax=axes, shrink=0.4, aspect=30)
    cbar.set_label('Relative Error Intensity', fontsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_error_distribution_plot(output_path):
    """Generate detailed error distribution plots"""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    fig.suptitle('Error Distribution Detailed Analysis', fontsize=20, fontweight='bold', y=0.98)

    results_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'results', 'evaluation_results.csv')
    results_path = os.path.abspath(results_path)
    _, results_data = load_csv_data(results_path)

    error_x = [d['error_x'] * 1000 for d in results_data]
    error_y = [d['error_y'] * 1000 for d in results_data]
    error_theta = [d['error_theta'] for d in results_data]

    # First row: Error histograms
    axes[0, 0].hist(error_x, bins=30, color=COLORS['primary'], alpha=0.75, edgecolor='white')
    axes[0, 0].axvline(np.mean(error_x), color=COLORS['error'], linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(error_x):.2f}um')
    axes[0, 0].set_xlabel('DX Error (um)', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].set_title('DX Error Distribution', fontsize=13, fontweight='bold')
    axes[0, 0].legend(fontsize=9)

    axes[0, 1].hist(error_y, bins=30, color=COLORS['accent1'], alpha=0.75, edgecolor='white')
    axes[0, 1].axvline(np.mean(error_y), color=COLORS['error'], linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(error_y):.2f}um')
    axes[0, 1].set_xlabel('DY Error (um)', fontsize=11)
    axes[0, 1].set_ylabel('Frequency', fontsize=11)
    axes[0, 1].set_title('DY Error Distribution', fontsize=13, fontweight='bold')
    axes[0, 1].legend(fontsize=9)

    axes[0, 2].hist(error_theta, bins=30, color=COLORS['secondary'], alpha=0.75, edgecolor='white')
    axes[0, 2].axvline(np.mean(error_theta), color=COLORS['error'], linestyle='--', linewidth=2,
                       label=f'Mean: {np.mean(error_theta):.3f}deg')
    axes[0, 2].set_xlabel('D-Theta Error (deg)', fontsize=11)
    axes[0, 2].set_ylabel('Frequency', fontsize=11)
    axes[0, 2].set_title('D-Theta Angle Error Distribution', fontsize=13, fontweight='bold')
    axes[0, 2].legend(fontsize=9)

    # Second row: Box plots and scatter
    box_data = [error_x, error_y, [e * 1000 for e in error_theta]]
    bp = axes[1, 0].boxplot(box_data, labels=['DX', 'DY', 'D-Theta x1000'], patch_artist=True)
    colors_box = [COLORS['primary'], COLORS['accent1'], COLORS['secondary']]
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1, 0].set_ylabel('Error Value', fontsize=11)
    axes[1, 0].set_title('Error Box Plot', fontsize=13, fontweight='bold')

    ax5 = axes[1, 1]
    samples = range(len(error_x))
    ax5.plot(samples, error_x, 'o-', alpha=0.6, label='DX', color=COLORS['primary'], markersize=4)
    ax5.plot(samples, error_y, 's-', alpha=0.6, label='DY', color=COLORS['accent1'], markersize=4)
    ax5.set_xlabel('Sample Index', fontsize=11)
    ax5.set_ylabel('Error (um)', fontsize=11)
    ax5.set_title('Error vs Sample', fontsize=13, fontweight='bold')
    ax5.legend(fontsize=9)
    ax5.set_ylim(0, 100)

    ax6 = axes[1, 2]
    scatter = ax6.scatter(error_x, error_y, c=samples, cmap='viridis', alpha=0.6, s=40)
    ax6.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax6.axvline(x=0, color='gray', linestyle='--', alpha=0.5)

    from matplotlib.patches import Ellipse
    cov = np.cov(error_x, error_y)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    ell = Ellipse(xy=(np.mean(error_x), np.mean(error_y)),
                  width=2*np.sqrt(eigenvalues[0])*2,
                  height=2*np.sqrt(eigenvalues[1])*2,
                  angle=angle, fill=False, color=COLORS['error'], linewidth=2)
    ax6.add_patch(ell)
    ax6.set_xlabel('DX Error (um)', fontsize=11)
    ax6.set_ylabel('DY Error (um)', fontsize=11)
    ax6.set_title('XY Error Correlation', fontsize=13, fontweight='bold')
    cbar = plt.colorbar(scatter, ax=ax6, shrink=0.8)
    cbar.set_label('Sample Index', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_summary_infographic(output_path):
    """Generate summary infographic"""
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(4, 4, figure=fig, hspace=0.3, wspace=0.3)

    fig.suptitle('TS-FlyAlign Vision Localization - Evaluation Report', fontsize=22, fontweight='bold', y=0.97)

    # Top row: Big numbers
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    ax1.text(0.5, 0.7, '100%', fontsize=48, ha='center', va='center',
            fontweight='bold', color=COLORS['success'])
    ax1.text(0.5, 0.3, 'Detection Rate', fontsize=14, ha='center', va='center', color=COLORS['gray'])

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    ax2.text(0.5, 0.7, '100um', fontsize=48, ha='center', va='center',
            fontweight='bold', color=COLORS['primary'])
    ax2.text(0.5, 0.3, 'P95 Position Error', fontsize=14, ha='center', va='center', color=COLORS['gray'])

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axis('off')
    ax3.text(0.5, 0.7, '0.019deg', fontsize=48, ha='center', va='center',
            fontweight='bold', color=COLORS['accent1'])
    ax3.text(0.5, 0.3, 'Angle Error (MAE)', fontsize=14, ha='center', va='center', color=COLORS['gray'])

    ax4 = fig.add_subplot(gs[0, 3])
    ax4.axis('off')
    ax4.text(0.5, 0.7, '172x', fontsize=48, ha='center', va='center',
            fontweight='bold', color=COLORS['secondary'])
    ax4.text(0.5, 0.3, 'Max Compensation Ratio', fontsize=14, ha='center', va='center', color=COLORS['gray'])

    # Middle: Velocity-error curve
    ax5 = fig.add_subplot(gs[1, :2])

    velocities = [20, 50, 100, 150]
    uncomp = [1.21, 2.95, 5.85, 8.75]
    comp = [0.0507, 0.0507, 0.0507, 0.0507]

    ax5.fill_between(velocities, comp, uncomp, alpha=0.3, color=COLORS['success'])
    ax5.plot(velocities, uncomp, 'o-', linewidth=2.5, markersize=12, color=COLORS['error'],
            label='Uncompensated')
    ax5.plot(velocities, comp, 's-', linewidth=2.5, markersize=12, color=COLORS['success'],
            label='Compensated')

    ax5.set_xlabel('Platform Velocity (mm/s)', fontsize=12)
    ax5.set_ylabel('Position Error (mm)', fontsize=12)
    ax5.set_title('Compensation Effect vs Velocity', fontsize=14, fontweight='bold')
    ax5.legend(loc='upper left', fontsize=10)
    ax5.set_xlim(0, 170)
    ax5.set_ylim(0, 10)
    ax5.axhline(y=0.1, color=COLORS['success'], linestyle='--', alpha=0.7)

    # Top-right: Perturbation error comparison
    ax6 = fig.add_subplot(gs[1, 2:])

    subsets = ['Clean', 'Illum.', 'Noise', 'Blur', 'Occl.', 'Persp.']
    error_means = [50.7, 49.6, 50.6, 51.9, 49.5, 337.8]
    std_errors = [18.4, 18.1, 16.9, 17.0, 18.4, 269.3]

    colors_bar = [COLORS['primary'] if e < 100 else COLORS['error'] for e in error_means]
    bars = ax6.bar(subsets, error_means, color=colors_bar, alpha=0.85, edgecolor='white', linewidth=2,
                   yerr=std_errors, capsize=5, error_kw={'linewidth': 1.5})

    ax6.set_ylabel('Position Error (um)', fontsize=12)
    ax6.set_title('Position Error by Perturbation Type', fontsize=14, fontweight='bold')
    ax6.axhline(y=100, color=COLORS['success'], linestyle='--', alpha=0.7, label='100um target')

    for bar, val in zip(bars, error_means):
        ax6.annotate(f'{val:.0f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords="offset points", ha='center', fontsize=10, fontweight='bold')

    # Bottom: Test results summary table
    ax7 = fig.add_subplot(gs[2:, :])
    ax7.axis('off')

    table_data = [
        ['Test Item', 'Condition', 'Samples', 'Detect Rate', 'P95 Error', 'Angle MAE', 'Rating'],
        ['Baseline', 'No perturbation', '200', '100%', '100.2um', '0.019deg', '*****'],
        ['Illumination', 'Brightness +/-30%', '200', '100%', '100.3um', '0.019deg', '*****'],
        ['Noise', 'Gaussian sigma=10', '200', '100%', '97.8um', '0.020deg', '*****'],
        ['Motion Blur', '10px move in exposure', '200', '100%', '98.8um', '0.019deg', '*****'],
        ['Occlusion', 'Mark occlusion 20%', '200', '100%', '107.6um', '0.020deg', '****'],
        ['Perspective', 'Angle change +/-30deg', '200', '100%', '1134.4um', '0.386deg', '***'],
    ]

    table = ax7.table(cellText=table_data[1:], colLabels=table_data[0],
                      loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.15, 2.2)

    for i in range(len(table_data[0])):
        table[(0, i)].set_facecolor(COLORS['primary'])
        table[(0, i)].set_text_props(color='white', weight='bold')

    for i in range(1, len(table_data)):
        for j in range(len(table_data[0])):
            if j == 6:
                rating = table_data[i][j]
                if '*****' in rating:
                    table[(i, j)].set_text_props(color=COLORS['success'], weight='bold')
                elif '****' in rating:
                    table[(i, j)].set_text_props(color=COLORS['accent1'], weight='bold')
                elif '***' in rating:
                    table[(i, j)].set_text_props(color=COLORS['error'], weight='bold')

    ax7.set_title('Detailed Test Results Summary', fontsize=14, fontweight='bold', pad=20)

    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def create_perspective_comparison(output_path):
    """Generate perspective perturbation comparison chart"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    fig.suptitle('Perspective Distortion Impact Analysis', fontsize=18, fontweight='bold', y=1.02)

    categories = ['Clean', 'Illumination', 'Noise', 'Blur', 'Occlusion', 'Perspective']
    error_x = [50.7, 49.6, 50.6, 51.9, 49.5, 337.8]
    error_y = [47.5, 49.8, 49.1, 51.0, 51.0, 331.3]
    error_theta = [0.019, 0.019, 0.020, 0.019, 0.020, 0.386]

    colors_normal = [COLORS['primary']] * 5
    colors_persp = [COLORS['error']]
    all_colors = colors_normal + colors_persp

    ax1 = axes[0]
    x_pos = np.arange(len(categories))
    bars = ax1.bar(x_pos, error_x, color=all_colors, alpha=0.85, edgecolor='white', linewidth=2)
    ax1.set_ylabel('DX MAE (um)', fontsize=12)
    ax1.set_title('X Direction Position Error', fontsize=14, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(categories, rotation=30, ha='right', fontsize=9)
    ax1.axhline(y=100, color=COLORS['success'], linestyle='--', alpha=0.7)

    for bar, val in zip(bars, error_x):
        ax1.annotate(f'{val:.0f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)

    ax2 = axes[1]
    bars = ax2.bar(x_pos, error_y, color=all_colors, alpha=0.85, edgecolor='white', linewidth=2)
    ax2.set_ylabel('DY MAE (um)', fontsize=12)
    ax2.set_title('Y Direction Position Error', fontsize=14, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(categories, rotation=30, ha='right', fontsize=9)
    ax2.axhline(y=100, color=COLORS['success'], linestyle='--', alpha=0.7)

    for bar, val in zip(bars, error_y):
        ax2.annotate(f'{val:.0f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)

    ax3 = axes[2]
    bars = ax3.bar(x_pos, [e * 1000 for e in error_theta], color=all_colors, alpha=0.85,
                  edgecolor='white', linewidth=2)
    ax3.set_ylabel('D-Theta MAE (mdeg)', fontsize=12)
    ax3.set_title('Angle Error', fontsize=14, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(categories, rotation=30, ha='right', fontsize=9)
    ax3.axhline(y=100, color=COLORS['success'], linestyle='--', alpha=0.7)

    for bar, val in zip(bars, error_theta):
        ax3.annotate(f'{val*1000:.0f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)

    fig.text(0.5, -0.02, 'Note: Error significantly increases under perspective distortion test conditions',
            ha='center', fontsize=11, style='italic', color=COLORS['gray'])

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    """Generate all beautiful figures"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    output_dir = os.path.join(project_root, 'data', 'results', 'figures')
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("TS-FlyAlign Figure Generator")
    print("=" * 60)

    create_performance_dashboard(os.path.join(output_dir, 'dashboard_performance.png'))
    create_flying_shot_comparison(os.path.join(output_dir, 'flying_shot_comparison.png'))
    create_robustness_heatmaps(os.path.join(output_dir, 'robustness_heatmaps.png'))
    create_error_distribution_plot(os.path.join(output_dir, 'error_distribution.png'))
    create_summary_infographic(os.path.join(output_dir, 'summary_infographic.png'))
    create_perspective_comparison(os.path.join(output_dir, 'perspective_comparison.png'))

    print("=" * 60)
    print(f"All figures saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()