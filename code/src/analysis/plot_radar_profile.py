# -*- coding: UTF-8 -*-
"""
Generate fig_radar_profile.png strictly from CSVs + retrieval_ndcg_results.json:
  (a) 6-axis normalized capability radar (every axis explicitly labeled with dataset & dim)
  (b) Dual-dataset d=64 frontier bubble plot (bubble size & label strictly use MINDCTR params
      to match the MINDCTR y-axis & LogLoss, eliminating the previous cross-dataset mismatch)
"""
import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
OUT_DIR = os.path.join(BASE_DIR, 'figures')
RIG_CSV = os.path.join(BASE_DIR, 'rigorous_results.csv')
EXT_CSV = os.path.join(BASE_DIR, 'extra_baselines_results.csv')
NDCG_JSON = os.path.join(BASE_DIR, 'retrieval_ndcg_results.json')


def _mean(df, ds, suite, model, col='test_AUC'):
    return float(df[(df['dataset'] == ds) & (df['suite'] == suite) & (df['model'] == model)][col].mean())


def _std(df, ds, suite, model, col='test_AUC'):
    g = df[(df['dataset'] == ds) & (df['suite'] == suite) & (df['model'] == model)][col]
    return float(g.std(ddof=1)) if len(g) > 1 else 0.0


def _first(df, ds, suite, model, col='test_AUC'):
    return float(df[(df['dataset'] == ds) & (df['suite'] == suite) & (df['model'] == model)][col].iloc[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rigorous_csv', type=str, default=None,
                        help='Path to main experiment CSV (default: code/rigorous_results.csv).')
    parser.add_argument('--extra_csv', type=str, default=None,
                        help='Path to extra baselines CSV (default: code/extra_baselines_results.csv if present).')
    parser.add_argument('--ndcg_json', type=str, default=NDCG_JSON)
    parser.add_argument('--out_dir', type=str, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    rig_path = os.path.abspath(args.rigorous_csv if args.rigorous_csv is not None else RIG_CSV)
    if not os.path.exists(rig_path):
        raise FileNotFoundError(f'Missing rigorous results CSV: {rig_path}')
    df = pd.read_csv(rig_path)
    print(f'[Input] rigorous_csv={rig_path} ({len(df)} rows)', flush=True)

    if args.extra_csv is not None:
        ext_path = os.path.abspath(args.extra_csv)
        if not os.path.exists(ext_path):
            raise FileNotFoundError(f'Explicitly specified extra_csv not found: {ext_path}')
        ext_df = pd.read_csv(ext_path)
        df = pd.concat([df, ext_df], ignore_index=True)
        print(f'[Input] extra_csv={ext_path} ({len(ext_df)} rows)', flush=True)
    elif os.path.exists(EXT_CSV):
        ext_df = pd.read_csv(EXT_CSV)
        df = pd.concat([df, ext_df], ignore_index=True)
        print(f'[Input] extra_csv={EXT_CSV} ({len(ext_df)} rows)', flush=True)
    else:
        print(f'[Input] extra_csv=(default missing, skipped) {EXT_CSV}', flush=True)

    ndcg_path = os.path.abspath(args.ndcg_json)
    if not os.path.exists(ndcg_path):
        raise FileNotFoundError(
            f'Missing {ndcg_path}. Run retrieval_ndcg.py with --save_json first.'
        )
    print(f'[Input] ndcg_json={ndcg_path}', flush=True)
    with open(ndcg_path, 'r', encoding='utf-8') as f:
        ndcg = json.load(f)

    avail_ds = set(df['dataset'].unique())
    missing_ds = [d for d in ('ML_1MCTR', 'MINDCTR') if d not in avail_ds]
    missing_ndcg = [k for k in ('ML_1MCTR_emb16', 'MINDCTR_emb16') if k not in ndcg]
    if missing_ds or missing_ndcg:
        raise ValueError(
            'plot_radar_profile.py is a dual-dataset figure requiring both ML_1MCTR and MINDCTR. '
            f'Missing CSV datasets: {missing_ds}; missing NDCG JSON keys: {missing_ndcg}.'
        )

    # Radar models & strictly labeled axes
    r_models = ['DIN', 'TWIN', 'DARE', 'DARE_TI']
    r_labels = {'DIN': 'DIN', 'TWIN': 'TWIN (Shared)', 'DARE': 'DARE (Decoupled)', 'DARE_TI': 'DARE-TI (Ours)'}
    r_ndcg_key = {'DIN': 'DIN', 'TWIN': 'TWIN', 'DARE': 'DARE', 'DARE_TI': 'DARE-TI'}
    r_colors = {'DIN': '#5d6d7e', 'TWIN': '#e74c3c', 'DARE': '#2e86de', 'DARE_TI': '#e67e22'}
    r_styles = {'DIN': ':', 'TWIN': '--', 'DARE': '-', 'DARE_TI': '-'}

    ml_ndcg = ndcg.get('ML_1MCTR_emb16', {})
    md_ndcg = ndcg.get('MINDCTR_emb16', {})

    axis_names = [
        'ML AUC\n(d=64, s0)',
        'MIND AUC\n(d=16, 3-seed)',
        'ML 1/LL\n(d=64, s0)',
        'ML NDCG@20\n(d=16, s0)',
        'MIND NDCG@20\n(d=16, s0)',
        'ML Stability\n(d=16, 1/std)',
    ]
    raw = {m: [
        _first(df, 'ML_1MCTR', 'main64', m, 'test_AUC'),
        _mean(df, 'MINDCTR', 'main16', m, 'test_AUC'),
        1.0 / _first(df, 'ML_1MCTR', 'main64', m, 'test_LOG_LOSS'),
        float(ml_ndcg[r_ndcg_key[m]]['NDCG@20']),
        float(md_ndcg[r_ndcg_key[m]]['NDCG@20']),
        1.0 / max(_std(df, 'ML_1MCTR', 'main16', m, 'test_AUC'), 1e-6),
    ] for m in r_models}

    # Normalize each axis to [0.25, 1.00]
    mat = np.array([raw[m] for m in r_models])
    mins = mat.min(axis=0)
    maxs = mat.max(axis=0)
    spans = np.where((maxs - mins) > 1e-12, maxs - mins, 1.0)
    norm = 0.25 + 0.75 * (mat - mins) / spans

    fig = plt.figure(figsize=(13.2, 5.1))
    ax1 = fig.add_subplot(121, polar=True)
    n_ax = len(axis_names)
    angles = np.linspace(0, 2 * np.pi, n_ax, endpoint=False).tolist()
    angles += angles[:1]
    ax1.set_theta_offset(np.pi / 2)
    ax1.set_theta_direction(-1)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(axis_names, fontsize=8.3, fontweight='bold')
    ax1.set_ylim(0, 1.08)
    ax1.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax1.set_yticklabels(['Min', '0.50', '0.75', 'Best'], fontsize=7.5, color='#666666')
    for idx, m in enumerate(r_models):
        vals = norm[idx].tolist() + [norm[idx, 0]]
        ax1.plot(angles, vals, linestyle=r_styles[m], linewidth=2.1, marker='o',
                 markersize=5.0, color=r_colors[m], label=r_labels[m])
        ax1.fill(angles, vals, alpha=0.10, color=r_colors[m])
    ax1.set_title('(a) 6-Axis Capability Radar (Normalized)', fontsize=11, fontweight='bold', pad=38)
    ax1.legend(loc='upper right', bbox_to_anchor=(1.36, 1.09), fontsize=8.0, framealpha=0.92)

    # Right: Dual-dataset d=64 frontier bubble plot (MINDCTR n_params & MINDCTR LL)
    ax2 = fig.add_subplot(122)
    points = [
        ('DeepFM', 'DeepFM', 'main64', 's', '#7f8c8d', (0, 14)),
        ('DCNv2', 'DCNv2', 'main64', '^', '#5d6d7e', (-10, -22)),
        ('FinalMLP', 'FinalMLP', 'main64', 'D', '#6c7a89', (16, -15)),
        ('DIN', 'DIN', 'main64', 'o', '#3498db', (24, 0)),
        ('TWIN', 'TWIN', 'main64', 'X', '#e74c3c', (6, -24)),
        ('TWIN_TI', 'TWIN-TI', 'main64', 'P', '#ec7063', (24, 4)),
        ('DARE', 'DARE (64/64)', 'main64', 'o', '#2980b9', (0, 16)),
        ('DARE_TI', 'DARE-TI (64/64)', 'main64', '*', '#e67e22', (-6, 15)),
        ('DARE_r64_a16', 'DARE (64/16)', 'efficiency', 'D', '#27ae60', (-42, 4)),
    ]
    xs = [_first(df, 'ML_1MCTR', su, k, 'test_AUC') for k, _, su, _, _, _ in points]
    ys = [_first(df, 'MINDCTR', su, k, 'test_AUC') for k, _, su, _, _, _ in points]
    ps_md = [_first(df, 'MINDCTR', su, k, 'n_params') for k, _, su, _, _, _ in points]
    lls_md = [_first(df, 'MINDCTR', su, k, 'test_LOG_LOSS') for k, _, su, _, _, _ in points]

    x_med, y_med = np.median(xs), np.median(ys)
    ax2.axvline(x_med, color='#95a5a6', linestyle=':', linewidth=1.1)
    ax2.axhline(y_med, color='#95a5a6', linestyle=':', linewidth=1.1)
    x_lo, x_hi = min(xs) - 0.0022, max(xs) + 0.0032
    y_lo, y_hi = min(ys) - 0.0018, max(ys) + 0.0022
    ax2.fill_between([x_med, x_hi], y_med, y_hi, color='#fcf3cf', alpha=0.45, zorder=0)
    ax2.text(x_hi - 0.0003, y_hi - 0.0004, 'High-Dim Optimal Zone\n(Both Datasets High AUC)',
             ha='right', va='top', fontsize=7.6, color='#9c640c', fontweight='bold')

    for (k, lbl, su, mk, col, off), xv, yv, pmd, lmd in zip(points, xs, ys, ps_md, lls_md):
        sz = (pmd / 1e6) * 145.0
        ax2.scatter(xv, yv, s=sz, marker=mk, color=col, edgecolor='#1c2833', linewidth=0.8, zorder=3, alpha=0.92)
        ax2.annotate(f'{lbl}\n({pmd/1e6:.2f}M, LL={lmd:.4f})',
                     (xv, yv), textcoords='offset points', xytext=off,
                     ha='center', fontsize=6.8, color='#1c2833',
                     bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.72),
                     arrowprops=dict(arrowstyle='-', color='#7f8c8d', lw=0.6) if max(abs(off[0]), abs(off[1])) > 10 else None)

    ax2.set_xlim(x_lo, x_hi)
    ax2.set_ylim(y_lo, y_hi)
    ax2.set_xlabel('ML_1MCTR Test AUC (d=64, seed=0)')
    ax2.set_ylabel('MINDCTR Test AUC (d=64, seed=0)')
    ax2.set_title('(b) Dual-Dataset d=64 Frontier\n(Size & Label = MINDCTR Params, MINDCTR LL)', fontsize=10.5, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    fig.tight_layout(w_pad=3.2)
    out_path = os.path.join(out_dir, 'fig_radar_profile.png')
    fig.savefig(out_path, dpi=240, bbox_inches='tight')
    plt.close(fig)
    print(f'[Output] Saved {out_path}', flush=True)


if __name__ == '__main__':
    main()
