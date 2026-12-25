# -*- coding: UTF-8 -*-
"""
Generate publication-grade, overlap-free figures for the final DARE course report
strictly from rigorous_results.csv, extra_baselines_results.csv, and latency_results.csv.
Supports both full (ML_1MCTR + MINDCTR) and single-dataset (--datasets ML_1MCTR) execution.
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['font.size'] = 10

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
OUT_DIR = os.path.join(BASE_DIR, 'figures')
CSV_PATH = os.path.join(BASE_DIR, 'rigorous_results.csv')
EXTRA_CSV_PATH = os.path.join(BASE_DIR, 'extra_baselines_results.csv')
LAT_CSV_PATH = os.path.join(BASE_DIR, 'latency_results.csv')
os.makedirs(OUT_DIR, exist_ok=True)


def load_data(rigorous_csv=None, extra_csv=None, latency_csv=None):
    rig_path = os.path.abspath(rigorous_csv if rigorous_csv is not None else CSV_PATH)
    if not os.path.exists(rig_path):
        raise FileNotFoundError(f'Missing rigorous results CSV: {rig_path}')
    df = pd.read_csv(rig_path)
    print(f'[Input] rigorous_csv={rig_path} ({len(df)} rows)', flush=True)

    if extra_csv is not None:
        ext_path = os.path.abspath(extra_csv)
        if not os.path.exists(ext_path):
            raise FileNotFoundError(f'Explicitly specified extra_csv not found: {ext_path}')
        ext_df = pd.read_csv(ext_path)
        df = pd.concat([df, ext_df], ignore_index=True)
        print(f'[Input] extra_csv={ext_path} ({len(ext_df)} rows)', flush=True)
    elif os.path.exists(EXTRA_CSV_PATH):
        ext_df = pd.read_csv(EXTRA_CSV_PATH)
        df = pd.concat([df, ext_df], ignore_index=True)
        print(f'[Input] extra_csv={EXTRA_CSV_PATH} ({len(ext_df)} rows)', flush=True)
    else:
        print(f'[Input] extra_csv=(default missing, skipped) {EXTRA_CSV_PATH}', flush=True)

    lat_df = None
    if latency_csv is not None:
        lat_path = os.path.abspath(latency_csv)
        if not os.path.exists(lat_path):
            raise FileNotFoundError(f'Explicitly specified latency_csv not found: {lat_path}')
        lat_df = pd.read_csv(lat_path)
        print(f'[Input] latency_csv={lat_path} ({len(lat_df)} rows)', flush=True)
    elif os.path.exists(LAT_CSV_PATH):
        lat_df = pd.read_csv(LAT_CSV_PATH)
        print(f'[Input] latency_csv={LAT_CSV_PATH} ({len(lat_df)} rows)', flush=True)
    else:
        print(f'[Input] latency_csv=(default missing, skipped) {LAT_CSV_PATH}', flush=True)
    return df, lat_df


def _safe_mean_std(sub, suite, model):
    g = sub[(sub['suite'] == suite) & (sub['model'] == model)]['test_AUC']
    if len(g) == 0:
        return np.nan, 0.0
    return float(g.mean()), float(g.std(ddof=1) if len(g) > 1 else 0.0)


def _safe_first(sub, suite, model, col='test_AUC'):
    g = sub[(sub['suite'] == suite) & (sub['model'] == model)][col]
    return float(g.iloc[0]) if len(g) > 0 else np.nan


def _safe_seed0(sub, suite, model, col='test_AUC'):
    g = sub[(sub['suite'] == suite) & (sub['model'] == model) & (sub['seed'] == 0)][col]
    return float(g.iloc[0]) if len(g) > 0 else np.nan


def _load_latency_pair(lat_df, ds_name):
    if lat_df is None:
        return None, None
    s = lat_df[lat_df['dataset'] == ds_name]
    if len(s) == 0:
        return None, None
    dare_keys = ['DARE_64_64', 'DARE_64_32', 'DARE_64_16', 'DARE_64_8']
    twin_keys = ['TWIN_64', 'TWIN_32', 'TWIN_16', 'TWIN_8']
    try:
        d_lat = [float(s[s['config'] == k]['latency_ms'].iloc[0]) for k in dare_keys]
        t_lat = [float(s[s['config'] == k]['latency_ms'].iloc[0]) for k in twin_keys]
        return d_lat, t_lat
    except IndexError:
        return None, None


def plot_main_comparison(df, datasets, out_dir=OUT_DIR):
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(6.8 * n, 4.7), squeeze=False)
    w = 0.36
    for idx, ds_name in enumerate(datasets):
        ax = axes[0, idx]
        sub = df[df['dataset'] == ds_name]
        if ds_name == 'ML_1MCTR':
            models = ['DeepFM', 'DCNv2', 'FinalMLP', 'CAN', 'DIEN', 'DIN', 'TWIN', 'DARE', 'DARE_TI']
            labels = ['DeepFM', 'DCNv2', 'FinalMLP', 'CAN', 'DIEN', 'DIN', 'TWIN', 'DARE', 'DARE-TI']
            c64 = '#FC766A'
            title = '(a) ML_1MCTR (Long Movie Sequences)' if n == 2 else 'ML_1MCTR (Long Movie Sequences)'
            ylim = (0.762, 0.799)
            tag_y = 0.7975
        else:
            models = ['DeepFM', 'DCNv2', 'FinalMLP', 'CAN', 'DIN', 'DIEN', 'TWIN', 'DARE', 'DARE_TI']
            labels = ['DeepFM', 'DCNv2', 'FinalMLP', 'CAN', 'DIN', 'DIEN', 'TWIN', 'DARE', 'DARE-TI']
            c64 = '#2ECC71'
            title = '(b) MINDCTR (Real News Impressions)' if n == 2 else 'MINDCTR (Real News Impressions)'
            ylim = (0.635, 0.6805)
            tag_y = 0.6788

        m16_mean, m16_std, m64_val = [], [], []
        for m in models:
            mu, sd = _safe_mean_std(sub, 'main16', m)
            m16_mean.append(mu)
            m16_std.append(sd)
            m64_val.append(_safe_first(sub, 'main64', m))

        x = np.arange(len(models))
        valid_16 = [i for i, v in enumerate(m16_mean) if not np.isnan(v)]
        b1 = ax.bar([x[i] - w/2 for i in valid_16], [m16_mean[i] for i in valid_16],
                    width=w, yerr=[m16_std[i] for i in valid_16], capsize=2.5,
                    color='#5B84B1', edgecolor='#2c3e50', linewidth=0.7, label='emb=16 (3-seed)')
        valid_64 = [i for i, v in enumerate(m64_val) if not np.isnan(v)]
        b2 = ax.bar([x[i] + w/2 for i in valid_64], [m64_val[i] for i in valid_64],
                    width=w, color=c64, edgecolor='#2c3e50', linewidth=0.7, label='emb=64 (seed=0)')

        if ds_name == 'MINDCTR':
            best_eff = _safe_first(sub, 'efficiency', 'DARE_r64_a16')
            if not np.isnan(best_eff):
                ax.axhline(best_eff, color='#1b7837', linestyle=':', linewidth=1.5,
                           label=f'DARE (64/16) = {best_eff:.4f}')
            for bar, i in zip(b1, valid_16):
                val, err = m16_mean[i], m16_std[i]
                ax.text(bar.get_x() + bar.get_width()/2, val + err + 0.0009, f'{val:.4f}',
                        ha='center', va='bottom', fontsize=6.5, color='#1f4e79', rotation=90,
                        bbox=dict(facecolor='white', edgecolor='none', pad=0.5, alpha=0.82))
        else:
            for bar, i in zip(b2, valid_64):
                val = m64_val[i]
                ax.text(bar.get_x() + bar.get_width()/2, val + 0.0007, f'{val:.4f}',
                        ha='center', va='bottom', fontsize=6.6, fontweight='bold', color='#a93226', rotation=90)

        ax.axvline(2.5, color='#7f8c8d', linestyle='--', linewidth=1.0, alpha=0.8)
        ax.text(1.0, tag_y, 'Context-CTR', ha='center', va='top', fontsize=8.3, color='#555555', fontweight='bold')
        ax.text(5.5, tag_y, 'Sequential / Long-Sequence CTR', ha='center', va='top', fontsize=8.3, color='#555555', fontweight='bold')
        ax.set_ylim(*ylim)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha='right', fontsize=9.0)
        ax.set_ylabel('Test AUC')
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(axis='y', linestyle='--', alpha=0.35)
        ax.legend(loc='lower right', fontsize=8.2, framealpha=0.92)

    fig.tight_layout()
    out = os.path.join(out_dir, 'fig2_main_comparison.png')
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print(f'[Output] Saved {out}', flush=True)


def plot_innovation_and_decay(df, datasets, out_dir=OUT_DIR):
    if 'ML_1MCTR' not in datasets:
        print('Skip fig3: ML_1MCTR not selected.')
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))
    sub_ml = df[df['dataset'] == 'ML_1MCTR']
    cats = ['TWIN\n(emb=64)', 'TWIN-TI\n(emb=64)', 'DARE\n(emb=64)', 'DARE-TI\n(emb=64)',
            'DARE\n(emb=16)', 'DARE-TI\nEmbOnly', 'DARE-TI\nDecayOnly']
    vals = [
        _safe_first(sub_ml, 'main64', 'TWIN'),
        _safe_first(sub_ml, 'main64', 'TWIN_TI'),
        _safe_first(sub_ml, 'main64', 'DARE'),
        _safe_first(sub_ml, 'main64', 'DARE_TI'),
        _safe_seed0(sub_ml, 'main16', 'DARE'),
        _safe_first(sub_ml, 'ablation', 'DARE_TI_EmbOnly'),
        _safe_first(sub_ml, 'ablation', 'DARE_TI_DecayOnly'),
    ]
    colors = ['#e74c3c', '#f39c12', '#2ecc71', '#1b7837', '#5dade2', '#85c1e9', '#1f618d']
    bars = ax1.bar(cats, vals, color=colors, width=0.58, edgecolor='#2c3e50', linewidth=0.7)
    ax1.axvline(3.5, color='gray', linestyle='--', linewidth=1.0)
    ax1.set_ylim(0.773, 0.796)
    ax1.set_ylabel('Test AUC (ML_1MCTR)')
    ax1.set_title('(a) Innovation Control & Component Ablation', fontsize=11, fontweight='bold')
    ax1.tick_params(axis='x', labelsize=8.2)
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width()/2, v + 0.0005, f'{v:.4f}', ha='center', va='bottom', fontsize=7.8, fontweight='bold')

    dt_hours = np.logspace(-2, 2.5, 200)
    alpha_ml = float(sub_ml[(sub_ml['suite'] == 'main16') & (sub_ml['model'] == 'DARE_TI')]['ti_alpha'].mean())
    w_ml = np.exp(-alpha_ml * np.log1p(dt_hours))
    ax2.plot(dt_hours, w_ml, linewidth=2.4, color='#2980b9', label=f'ML_1MCTR Movies (learned α = {alpha_ml:.2f})')
    alpha_md = np.nan
    if 'MINDCTR' in datasets and len(df[df['dataset'] == 'MINDCTR']) > 0:
        sub_md = df[df['dataset'] == 'MINDCTR']
        a_s = sub_md[(sub_md['suite'] == 'main16') & (sub_md['model'] == 'DARE_TI')]['ti_alpha']
        if len(a_s) > 0:
            alpha_md = float(a_s.mean())
            w_md = np.exp(-alpha_md * np.log1p(dt_hours))
            ax2.plot(dt_hours, w_md, linewidth=2.4, color='#d35400', label=f'MINDCTR News (learned α = {alpha_md:.2f})')
    ax2.set_xscale('log')
    ax2.set_xticks([0.0167, 0.25, 1, 6, 24, 168])
    ax2.set_xticklabels(['1m', '15m', '1h', '6h', '1d', '7d'])
    ax2.set_xlabel('Elapsed Time Since Historical Behavior (Δt)')
    ax2.set_ylabel('Relative Attention Weight Factor')
    ax2.set_title('(b) Learned Physical Time-Decay Curves', fontsize=11, fontweight='bold')
    ax2.grid(True, which='both', linestyle='--', alpha=0.3)
    ax2.legend(loc='upper right', fontsize=8.8)

    fig.tight_layout()
    out = os.path.join(out_dir, 'fig3_innovation_decay.png')
    fig.savefig(out, dpi=240)
    plt.close(fig)
    md_msg = f'{alpha_md:.3f}' if not np.isnan(alpha_md) else 'N/A'
    print(f'[Output] Saved {out} (alpha_ml={alpha_ml:.3f}, alpha_md={md_msg})', flush=True)


def plot_efficiency_tradeoff(df, lat_df, datasets, out_dir=OUT_DIR):
    if lat_df is None:
        print('Skip fig5: latency_results.csv not found. Run: python analysis/efficiency.py')
        return
    avail = [d for d in datasets if _load_latency_pair(lat_df, d)[0] is not None]
    if not avail:
        print('Skip fig5: no matching dataset rows in latency_results.csv.')
        return
    fig, axes = plt.subplots(1, len(avail), figsize=(5.9 * len(avail), 4.2), squeeze=False)
    d_labels = ['d_Att=64', '32', '16', '8']
    for idx, ds_name in enumerate(avail):
        ax = axes[0, idx]
        sub = df[df['dataset'] == ds_name]
        d_lat, t_lat = _load_latency_pair(lat_df, ds_name)
        drop_pct = (1.0 - d_lat[-1] / d_lat[0]) * 100.0
        print(f'[Stats] fig5 {ds_name}: DARE 64/64->64/8 latency {d_lat[0]:.3f} -> {d_lat[-1]:.3f} ms (-{drop_pct:.2f}%)', flush=True)
        d_auc = [
            _safe_first(sub, 'main64', 'DARE'),
            _safe_first(sub, 'efficiency', 'DARE_r64_a32'),
            _safe_first(sub, 'efficiency', 'DARE_r64_a16'),
            _safe_first(sub, 'efficiency', 'DARE_r64_a8'),
        ]
        t_auc = [
            _safe_first(sub, 'main64', 'TWIN'),
            _safe_first(sub, 'efficiency', 'TWIN_d32'),
            _safe_seed0(sub, 'main16', 'TWIN'),
            _safe_first(sub, 'efficiency', 'TWIN_d8'),
        ]
        ax.plot(d_lat, d_auc, marker='o', linewidth=2.2, markersize=7, color='#2ecc71', label='DARE (d_Repr=64, varying d_Att)')
        ax.plot(t_lat, t_auc, marker='s', linewidth=2.0, markersize=6.5, linestyle='--', color='#e74c3c', label='TWIN (shared d = 64, 32, 16, 8)')
        for lx, ly, dl in zip(d_lat, d_auc, d_labels):
            x_off = -6 if dl == 'd_Att=64' else 0
            ax.annotate(dl, (lx, ly), textcoords='offset points', xytext=(x_off, 7), ha='center', fontsize=8, color='#1b7837', fontweight='bold')
        for lx, ly, dl in zip(t_lat, t_auc, ['64', '32', '16', '8']):
            ax.annotate(dl, (lx, ly), textcoords='offset points', xytext=(0, -13), ha='center', fontsize=8, color='#c0392b')
        ax.set_xlabel('GPU Inference Latency (ms / 1024-batch, L=200)')
        ax.set_ylabel('Test AUC (Same Dataset)')
        prefix = f'({"ab"[idx]}) ' if len(avail) == 2 else ''
        ax.set_title(f'{prefix}{ds_name}: Latency vs. Test AUC', fontsize=11, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.legend(loc='upper right' if ds_name == 'ML_1MCTR' else 'lower right', fontsize=8.3)
        ax.set_ylim(0.775, 0.798) if ds_name == 'ML_1MCTR' else ax.set_ylim(0.654, 0.672)
        all_x = d_lat + t_lat
        ax.set_xlim(min(all_x) - 1.5, max(all_x) + 1.8)
        badge_pos = (0.03, 0.05, 'left', 'bottom') if ds_name == 'ML_1MCTR' else (0.03, 0.95, 'left', 'top')
        ax.text(
            badge_pos[0], badge_pos[1],
            f'Latency reduction (d_Att 64→8): {drop_pct:.2f}%',
            transform=ax.transAxes, ha=badge_pos[2], va=badge_pos[3],
            fontsize=8.0, fontweight='bold', color='#1b7837',
            bbox=dict(boxstyle='round,pad=0.3', fc='#eafaf1', ec='#2ecc71', alpha=0.95),
            zorder=5
        )

    fig.tight_layout()
    out = os.path.join(out_dir, 'fig5_efficiency_tradeoff.png')
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print(f'[Output] Saved {out}', flush=True)


def plot_sensitivity_k(df, datasets, out_dir=OUT_DIR):
    ks = [5, 10, 20, 50, 100]
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.7 * len(datasets), 4.0), squeeze=False)
    for idx, ds_name in enumerate(datasets):
        ax = axes[0, idx]
        sub = df[df['dataset'] == ds_name]
        t_vals, d_vals = [], []
        for k in ks:
            if k == 20:
                t_vals.append(_safe_seed0(sub, 'main16', 'TWIN'))
                d_vals.append(_safe_seed0(sub, 'main16', 'DARE'))
            else:
                t_vals.append(_safe_first(sub, 'sens_k', f'TWIN_k{k}'))
                d_vals.append(_safe_first(sub, 'sens_k', f'DARE_k{k}'))
        ax.plot(ks, t_vals, marker='s', linewidth=2.0, markersize=6.5, color='#e74c3c', label='TWIN (Shared)')
        ax.plot(ks, d_vals, marker='o', linewidth=2.2, markersize=6.8, color='#2ecc71', label='DARE (Decoupled)')
        ax.set_xticks(ks)
        ax.set_xlabel('Retrieve Number K (out of 200)')
        ax.set_ylabel('Test AUC')
        med = 321 if ds_name == 'ML_1MCTR' else 223
        prefix = f'({"ab"[idx]}) ' if len(datasets) == 2 else ''
        ax.set_title(f'{prefix}{ds_name} (L=200, Median Hist={med})', fontsize=11, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.legend(loc='lower right', fontsize=8.8)

    fig.tight_layout()
    out = os.path.join(out_dir, 'fig6_sensitivity_k.png')
    fig.savefig(out, dpi=240)
    plt.close(fig)
    print(f'[Output] Saved {out}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', type=str, default=None,
                        help='Comma-separated datasets, e.g. ML_1MCTR,MINDCTR (auto-detected from CSV if omitted).')
    parser.add_argument('--rigorous_csv', type=str, default=None,
                        help='Path to main experiment CSV (default: code/rigorous_results.csv).')
    parser.add_argument('--extra_csv', type=str, default=None,
                        help='Path to extra baselines CSV (default: code/extra_baselines_results.csv if present).')
    parser.add_argument('--latency_csv', type=str, default=None,
                        help='Path to GPU latency CSV (default: code/latency_results.csv if present).')
    parser.add_argument('--out_dir', type=str, default=OUT_DIR,
                        help='Output directory for generated PNGs (default: code/figures).')
    args = parser.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    df, lat_df = load_data(args.rigorous_csv, args.extra_csv, args.latency_csv)
    avail_ds = set(df['dataset'].unique())
    if args.datasets:
        ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
        missing_ds = [d for d in ds_list if d not in avail_ds]
        if missing_ds:
            raise ValueError(f'Requested dataset(s) {missing_ds} not found in loaded CSVs (available: {sorted(avail_ds)}).')
    else:
        ds_list = [d for d in ('ML_1MCTR', 'MINDCTR') if d in avail_ds]
    if not ds_list:
        raise ValueError(f'No supported datasets found in loaded CSVs (available: {sorted(avail_ds)}).')
    print(f'[Config] datasets={ds_list} | out_dir={out_dir}', flush=True)
    plot_main_comparison(df, ds_list, out_dir=out_dir)
    plot_innovation_and_decay(df, ds_list, out_dir=out_dir)
    plot_efficiency_tradeoff(df, lat_df, ds_list, out_dir=out_dir)
    plot_sensitivity_k(df, ds_list, out_dir=out_dir)
