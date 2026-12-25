# -*- coding: UTF-8 -*-
"""
Generate fig_arch_dare_ti.png programmatically, reading live α values from
rigorous_results.csv and real speedup from latency_results.csv (no stale constants).
"""
import os
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
RIG_CSV = os.path.join(BASE_DIR, 'rigorous_results.csv')
LAT_CSV = os.path.join(BASE_DIR, 'latency_results.csv')
OUT_DIR = os.path.join(BASE_DIR, 'figures')


def box(ax, x, y, w, h, title, subtitle, fc, ec, lw=1.2, title_col='#1c2833', title_fs=8.6, sub_fs=6.9):
    patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.02',
                           facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.63, title, ha='center', va='center',
                fontsize=title_fs, fontweight='bold', color=title_col, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha='center', va='center',
                fontsize=sub_fs, color='#34495e', zorder=4)
    else:
        ax.text(x + w / 2, y + h * 0.50, title, ha='center', va='center',
                fontsize=title_fs, fontweight='bold', color=title_col, zorder=4)


def arrow(ax, x1, y1, x2, y2, col='#2c3e50', ls='-', lw=1.35, rad=0.0):
    ar = FancyArrowPatch((x1, y1), (x2, y2),
                         arrowstyle='-|>,head_length=4.5,head_width=2.6',
                         connectionstyle=f'arc3,rad={rad}',
                         linestyle=ls, linewidth=lw, color=col, zorder=2)
    ax.add_patch(ar)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rigorous_csv', type=str, default=None,
                        help='Path to main experiment CSV (default: code/rigorous_results.csv if present).')
    parser.add_argument('--latency_csv', type=str, default=None,
                        help='Path to GPU latency CSV (default: code/latency_results.csv if present).')
    parser.add_argument('--datasets', type=str, default=None,
                        help='Comma-separated datasets to display stats for (default: auto-detected from loaded CSVs).')
    parser.add_argument('--out_dir', type=str, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    rig = None
    if args.rigorous_csv is not None:
        rig_path = os.path.abspath(args.rigorous_csv)
        if not os.path.exists(rig_path):
            raise FileNotFoundError(f'Explicitly specified rigorous_csv not found: {rig_path}')
        rig = pd.read_csv(rig_path)
        print(f'[Input] rigorous_csv={rig_path} ({len(rig)} rows)', flush=True)
    elif os.path.exists(RIG_CSV):
        rig = pd.read_csv(RIG_CSV)
        print(f'[Input] rigorous_csv={RIG_CSV} ({len(rig)} rows)', flush=True)
    else:
        print(f'[Input] rigorous_csv=(default missing, skipped) {RIG_CSV}', flush=True)

    lat = None
    if args.latency_csv is not None:
        lat_path = os.path.abspath(args.latency_csv)
        if not os.path.exists(lat_path):
            raise FileNotFoundError(f'Explicitly specified latency_csv not found: {lat_path}')
        lat = pd.read_csv(lat_path)
        print(f'[Input] latency_csv={lat_path} ({len(lat)} rows)', flush=True)
    elif os.path.exists(LAT_CSV):
        lat = pd.read_csv(LAT_CSV)
        print(f'[Input] latency_csv={LAT_CSV} ({len(lat)} rows)', flush=True)
    else:
        print(f'[Input] latency_csv=(default missing, skipped) {LAT_CSV}', flush=True)

    avail_ds = set()
    if rig is not None and 'dataset' in rig.columns:
        avail_ds |= set(rig['dataset'].unique())
    if lat is not None and 'dataset' in lat.columns:
        avail_ds |= set(lat['dataset'].unique())
    if args.datasets:
        ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
        if not ds_list:
            raise ValueError('--datasets was provided but contained no dataset names.')
        missing_ds = [d for d in ds_list if avail_ds and d not in avail_ds]
        if missing_ds:
            raise ValueError(f'Requested dataset(s) {missing_ds} not found in loaded CSVs (available: {sorted(avail_ds)}).')
    else:
        ds_list = [d for d in ('ML_1MCTR', 'MINDCTR') if d in avail_ds]
    print(f'[Config] datasets={ds_list} | out_dir={out_dir}', flush=True)

    alpha_parts = []
    alpha_log = []
    if rig is not None:
        if 'ML_1MCTR' in ds_list:
            s = rig[(rig['dataset'] == 'ML_1MCTR') & (rig['suite'] == 'main16') & (rig['model'] == 'DARE_TI')]['ti_alpha']
            if len(s) > 0:
                a_ml = float(s.mean())
                alpha_parts.append(f'ML α={a_ml:.3f}')
                alpha_log.append(f'alpha_ml={a_ml:.3f}')
        if 'MINDCTR' in ds_list:
            s = rig[(rig['dataset'] == 'MINDCTR') & (rig['suite'] == 'main16') & (rig['model'] == 'DARE_TI')]['ti_alpha']
            if len(s) > 0:
                a_md = float(s.mean())
                alpha_parts.append(f'MIND α={a_md:.3f}')
                alpha_log.append(f'alpha_md={a_md:.3f}')
    alpha_str = ' | '.join(alpha_parts) if alpha_parts else 'Learned Decay α'

    def _drop_pct(ds_name):
        if lat is None or ds_name not in ds_list:
            return None
        sub = lat[lat['dataset'] == ds_name]
        r64 = sub[sub['config'] == 'DARE_64_64']['latency_ms']
        r8 = sub[sub['config'] == 'DARE_64_8']['latency_ms']
        if len(r64) == 0 or len(r8) == 0:
            return None
        v64, v8 = float(r64.iloc[0]), float(r8.iloc[0])
        return (1.0 - v8 / v64) * 100.0 if v64 > 0 else None

    ml_drop = _drop_pct('ML_1MCTR')
    md_drop = _drop_pct('MINDCTR')
    if ml_drop is not None and md_drop is not None:
        spd_str = f'Lat. reduction {ml_drop:.1f}%–{md_drop:.1f}% @ d_Att=8'
    elif ml_drop is not None:
        spd_str = f'ML lat. reduction {ml_drop:.1f}% @ d_Att=8'
    elif md_drop is not None:
        spd_str = f'MIND lat. reduction {md_drop:.1f}% @ d_Att=8'
    else:
        spd_str = 'Asymmetric d_Att << d_Repr'
    print(f'[Stats] {", ".join(alpha_log) if alpha_log else "alpha=N/A"} | {spd_str}', flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2))
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

    # Legend bar at top
    legend_handles = [
        plt.Line2D([0], [0], color='#2c3e50', lw=1.6, label='Forward Flow'),
        plt.Line2D([0], [0], color='#c0392b', lw=1.6, ls='--', label='Conflicting Grad'),
        plt.Line2D([0], [0], color='#2980b9', lw=1.6, ls='--', label='Isolated Att Grad'),
        plt.Line2D([0], [0], color='#1e8449', lw=1.6, ls='--', label='Isolated Repr Grad'),
        plt.Line2D([0], [0], color='#d35400', lw=1.6, ls='-', label='Physical Time Prior (Ours)'),
    ]
    fig.legend(handles=legend_handles, loc='upper center', ncol=5, frameon=False,
               fontsize=8.6, bbox_to_anchor=(0.5, 0.995))

    # --- Panel (a): TWIN ---
    ax = axes[0]
    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.92, boxstyle='round,pad=0.01,rounding_size=0.025',
                                fc='#fffafa', ec='#d98880', lw=1.2, zorder=0))
    ax.text(0.06, 0.895, '(a) TWIN (Shared Embedding)', fontsize=9.8, fontweight='bold', color='#922b21')
    box(ax, 0.20, 0.72, 0.60, 0.11, 'Main MLP', 'BCE Loss (L_main)', '#f8f9f9', '#7f8c8d')
    box(ax, 0.06, 0.49, 0.41, 0.14, 'Attention GSU', 'Dot-Prod + Top-K', '#fdedec', '#c0392b', title_col='#922b21')
    box(ax, 0.53, 0.49, 0.41, 0.14, 'Repr. ESU', 'Top-K Agg + TR + Avg', '#fef5e7', '#ca6f1e', title_col='#935116')
    box(ax, 0.12, 0.27, 0.76, 0.12, 'Gradient Collision: g_att + g_repr', 'Domination & Negative Cosine Conflict', '#fdedec', '#c0392b', lw=1.1, title_col='#922b21')
    box(ax, 0.10, 0.07, 0.80, 0.12, 'Single Shared Table E', 'Item ID · Category · Rel-Pos (Shared)', '#fadbd8', '#b03a2e', title_col='#78281f')
    arrow(ax, 0.47, 0.56, 0.53, 0.56, '#2c3e50')
    arrow(ax, 0.73, 0.63, 0.56, 0.72, '#2c3e50')
    arrow(ax, 0.22, 0.19, 0.22, 0.49, '#2c3e50', rad=-0.22)
    arrow(ax, 0.78, 0.19, 0.78, 0.49, '#2c3e50', rad=0.22)
    arrow(ax, 0.28, 0.49, 0.36, 0.39, '#c0392b', ls='--')
    arrow(ax, 0.72, 0.49, 0.64, 0.39, '#c0392b', ls='--')
    arrow(ax, 0.50, 0.27, 0.50, 0.19, '#c0392b', ls='--')

    # --- Panel (b): DARE ---
    ax = axes[1]
    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.92, boxstyle='round,pad=0.01,rounding_size=0.025',
                                fc='#f8fbff', ec='#85c1e9', lw=1.2, zorder=0))
    ax.text(0.06, 0.895, '(b) DARE (Decoupled Tables)', fontsize=9.8, fontweight='bold', color='#1b4f72')
    box(ax, 0.06, 0.72, 0.41, 0.11, 'Aux MLP -> L_aux', 'Pre-Search Dense Grad', '#ebf5fb', '#2980b9', title_col='#1b4f72')
    box(ax, 0.53, 0.72, 0.41, 0.11, 'Main MLP -> L_main', 'Total: L_main + L_aux', '#eafaf1', '#1e8449', title_col='#145a32')
    box(ax, 0.06, 0.49, 0.41, 0.14, 'Attention GSU', 'Semantic + Rel-Pos\nTop-K + Full Softmax', '#ebf5fb', '#2980b9', title_col='#1b4f72')
    box(ax, 0.53, 0.49, 0.41, 0.14, 'Repr. ESU', 'Top-K Weights × E_Repr\n+ TR + MeanPool', '#eafaf1', '#1e8449', title_col='#145a32')
    box(ax, 0.06, 0.07, 0.41, 0.14, 'E_Att (d_Att <= d_Repr)', spd_str, '#d6eaf8', '#2471a3', title_col='#1b4f72', sub_fs=6.0)
    box(ax, 0.53, 0.07, 0.41, 0.14, 'E_Repr (d_Repr = 64)', 'High-Capacity Semantics', '#d5f5e3', '#1e8449', title_col='#145a32')
    ax.plot([0.50, 0.50], [0.06, 0.45], ls=':', color='#95a5a6', lw=1.2)
    ax.text(0.50, 0.34, 'Decoupled', ha='center', va='center', fontsize=7.0,
            bbox=dict(boxstyle='round,pad=0.2', fc='#ecf0f1', ec='#bdc3c7'))
    arrow(ax, 0.26, 0.63, 0.26, 0.72, '#2980b9')
    arrow(ax, 0.74, 0.63, 0.74, 0.72, '#1e8449')
    arrow(ax, 0.47, 0.56, 0.53, 0.56, '#2c3e50')
    arrow(ax, 0.22, 0.21, 0.22, 0.49, '#2c3e50')
    arrow(ax, 0.70, 0.21, 0.70, 0.49, '#2c3e50')
    arrow(ax, 0.31, 0.49, 0.31, 0.21, '#2980b9', ls='--')
    arrow(ax, 0.79, 0.49, 0.79, 0.21, '#1e8449', ls='--')
    ax.text(0.35, 0.35, 'g_att\nonly', ha='left', va='center', fontsize=6.8, color='#1b4f72', fontweight='bold')
    ax.text(0.82, 0.35, 'g_repr\nonly', ha='left', va='center', fontsize=6.8, color='#145a32', fontweight='bold')

    # --- Panel (c): DARE-TI ---
    ax = axes[2]
    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.92, boxstyle='round,pad=0.01,rounding_size=0.025',
                                fc='#fffaf2', ec='#f0b27a', lw=1.2, zorder=0))
    ax.text(0.06, 0.895, '(c) DARE-TI (Time-Aware Att)', fontsize=9.8, fontweight='bold', color='#a04000')
    box(ax, 0.06, 0.72, 0.41, 0.11, 'Aux MLP -> L_aux', 'Supervises α & E_Att^Δt', '#fef5e7', '#d35400', title_col='#a04000')
    box(ax, 0.53, 0.72, 0.41, 0.11, 'Main MLP -> L_main', 'CTR Prediction', '#eafaf1', '#1e8449', title_col='#145a32')
    box(ax, 0.06, 0.49, 0.41, 0.14, 'Time-Aware Score s_i^TI', 's_i + Δt-Bucket Dot\n- softplus(θ_α)·ln(1+Δt_h)', '#fdebd0', '#d35400', title_col='#a04000', sub_fs=6.4)
    box(ax, 0.53, 0.49, 0.41, 0.14, 'Repr. ESU', 'Clean E_Repr Aggregation\n(Zero Time Noise)', '#eafaf1', '#1e8449', title_col='#145a32')
    box(ax, 0.06, 0.27, 0.41, 0.13, 'Physical Δt (in sec)', f'32 Log-Time Buckets\n{alpha_str}', '#fef5e7', '#d35400', title_col='#a04000', sub_fs=6.2)
    box(ax, 0.06, 0.07, 0.41, 0.13, 'E_Att + E_Att^Δt + θ_α', 'Time Prior Solely in Att', '#fad7a0', '#ca6f1e', title_col='#7e5109')
    box(ax, 0.53, 0.07, 0.41, 0.13, 'Untouched E_Repr', 'Preserves Semantic Disc.', '#d5f5e3', '#1e8449', title_col='#145a32')
    arrow(ax, 0.26, 0.20, 0.26, 0.27, '#d35400')
    arrow(ax, 0.26, 0.40, 0.26, 0.49, '#d35400')
    arrow(ax, 0.26, 0.63, 0.26, 0.72, '#d35400')
    arrow(ax, 0.47, 0.56, 0.53, 0.56, '#2c3e50')
    arrow(ax, 0.74, 0.20, 0.74, 0.49, '#1e8449')
    arrow(ax, 0.74, 0.63, 0.74, 0.72, '#1e8449')

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(out_dir, 'fig_arch_dare_ti.png')
    fig.savefig(out_path, dpi=240, bbox_inches='tight')
    plt.close(fig)
    print(f'[Output] Saved {out_path} ({", ".join(alpha_log) if alpha_log else "alpha=N/A"}, {spd_str})', flush=True)


if __name__ == '__main__':
    main()
