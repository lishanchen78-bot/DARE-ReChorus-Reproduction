# -*- coding: UTF-8 -*-
"""
Generate fig_dataset_dist.png: test-set user history sequence length distributions
(violin + box plot & empirical CDF) from available ML_1MCTR / MINDCTR datasets.
Supports auto-detection (default) and explicit --datasets selection (e.g. ML_1MCTR).
"""
import os
import sys
import pickle
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from helpers.ContextSeqReader import ContextSeqReader

plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['font.size'] = 10

SUPPORTED_DATASETS = ('ML_1MCTR', 'MINDCTR')
REQUIRED_CSVS = ('train.csv', 'dev.csv', 'test.csv', 'item_meta.csv')
DATASET_META = {
    'ML_1MCTR': {'legend': 'ML_1MCTR Movies', 'short': 'ML', 'violin_color': '#5B84B1', 'line_color': '#2471a3'},
    'MINDCTR': {'legend': 'MINDCTR News', 'short': 'MIND', 'violin_color': '#45B39D', 'line_color': '#1e8449'},
}


def missing_dataset_files(data_dir, dataset_name):
    ds_dir = os.path.join(data_dir, dataset_name)
    pkl = os.path.join(ds_dir, 'ContextSeqReader_context101.pkl')
    if os.path.exists(pkl):
        return []
    return [os.path.join(ds_dir, fn) for fn in REQUIRED_CSVS if not os.path.exists(os.path.join(ds_dir, fn))]


def load_test_lengths(data_dir, dataset_name):
    missing = missing_dataset_files(data_dir, dataset_name)
    if missing:
        raise FileNotFoundError(
            f'Dataset {dataset_name} is missing or incomplete under {data_dir}. '
            f'Missing file(s): {", ".join(missing)}'
        )
    pkl = os.path.join(data_dir, dataset_name, 'ContextSeqReader_context101.pkl')
    if os.path.exists(pkl):
        print(f'[Input] Loading cached corpus: {pkl}', flush=True)
        with open(pkl, 'rb') as f:
            corpus = pickle.load(f)
    else:
        print(f'[Input] Reading dataset CSVs from: {os.path.join(data_dir, dataset_name)}', flush=True)
        p = argparse.ArgumentParser()
        p = ContextSeqReader.parse_data_args(p)
        a, _ = p.parse_known_args(['--dataset', dataset_name, '--path', data_dir])
        a.include_item_features = 1
        a.include_situation_features = 1
        a.include_user_features = 0
        corpus = ContextSeqReader(a)
    pos = corpus.data_df['test']['position'].to_numpy(dtype=np.int64)
    return pos[pos > 0]


def resolve_datasets(data_dir, explicit_datasets):
    if explicit_datasets is not None:
        ds_list = [x.strip() for x in explicit_datasets.split(',') if x.strip()]
        if not ds_list:
            raise ValueError('--datasets was provided but contained no dataset names.')
        for name in ds_list:
            missing = missing_dataset_files(data_dir, name)
            if missing:
                raise FileNotFoundError(
                    f'Requested dataset "{name}" is missing or incomplete under {data_dir}. '
                    f'Missing file(s): {", ".join(missing)}'
                )
        return ds_list

    available = [d for d in SUPPORTED_DATASETS if not missing_dataset_files(data_dir, d)]
    if not available:
        raise FileNotFoundError(
            f'No supported dataset ({", ".join(SUPPORTED_DATASETS)}) found under {data_dir}. '
            'Prepare ML_1MCTR (download_ml1m.py + build_ml1mctr.py) or pass --data_dir.'
        )
    return available


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', type=str, default=None,
                        help='Comma-separated datasets, e.g. ML_1MCTR or ML_1MCTR,MINDCTR (auto-detected if omitted).')
    parser.add_argument('--data_dir', type=str,
                        default=os.path.abspath(os.path.join(SRC_DIR, '..', 'data')))
    parser.add_argument('--out_dir', type=str,
                        default=os.path.abspath(os.path.join(SRC_DIR, '..', 'figures')))
    args = parser.parse_args()
    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    ds_list = resolve_datasets(data_dir, args.datasets)
    print(f'[Input] data_dir={data_dir} | datasets={ds_list}', flush=True)

    arrays = []
    stats = {}
    for name in ds_list:
        arr = load_test_lengths(data_dir, name)
        if len(arr) == 0:
            raise ValueError(f'Dataset {name} produced zero test rows with position > 0.')
        arrays.append(arr)
        stats[name] = {
            'n': len(arr),
            'mean': float(arr.mean()),
            'median': float(np.median(arr)),
            'ge200': float((arr >= 200).mean() * 100.0),
            'gt20': float((arr > 20).mean() * 100.0),
        }
        print(f'{name}: N={stats[name]["n"]:,}, mean={stats[name]["mean"]:.2f}, '
              f'median={stats[name]["median"]:.1f}, >=200={stats[name]["ge200"]:.2f}%, >20={stats[name]["gt20"]:.2f}%')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2 if len(ds_list) > 1 else 11.4, 4.3))
    positions = list(range(1, len(ds_list) + 1))

    # Left: violin + boxplot (log scale)
    vp = ax1.violinplot(arrays, positions=positions, widths=0.68 if len(ds_list) > 1 else 0.52,
                        showmeans=False, showmedians=False, showextrema=False)
    for body, name in zip(vp['bodies'], ds_list):
        col = DATASET_META.get(name, {}).get('violin_color', '#5B84B1')
        body.set_facecolor(col)
        body.set_edgecolor('#2c3e50')
        body.set_alpha(0.45)
        body.set_linewidth(0.8)

    bp = ax1.boxplot(arrays, positions=positions, widths=0.22 if len(ds_list) > 1 else 0.16, patch_artist=True,
                     showfliers=False, medianprops=dict(color='#c0392b', linewidth=2.0),
                     whiskerprops=dict(color='#2c3e50'), capprops=dict(color='#2c3e50'))
    for patch, name in zip(bp['boxes'], ds_list):
        col = DATASET_META.get(name, {}).get('violin_color', '#5B84B1')
        patch.set_facecolor(col)
        patch.set_alpha(0.85)

    ax1.axhline(20, color='#c0392b', linestyle='--', linewidth=1.3, label='Short Window (L=20)')
    ax1.axhline(200, color='#1b4f72', linestyle='-.', linewidth=1.3, label='Long Window (L=200)')
    ax1.set_yscale('log')
    ax1.set_ylim(1, 2500)
    ax1.set_yticks([1, 5, 20, 50, 200, 500, 1500])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xticks(positions)
    ax1.set_xticklabels([f'{name}\n(Test N={stats[name]["n"]:,})' for name in ds_list], fontweight='bold')
    ax1.set_ylabel('User History Length (Log Scale)')
    ax1.set_title('(a) Test Sequence Length Density (Violin + Box)', fontsize=11, fontweight='bold')
    for pos_x, name in zip(positions, ds_list):
        x_off = 0.36 if len(ds_list) > 1 else 0.30
        y_mul = 1.15 if name == 'ML_1MCTR' else 1.05
        ax1.text(pos_x + x_off, stats[name]['median'] * y_mul,
                 f'Median: {stats[name]["median"]:.0f}\nMean: {stats[name]["mean"]:.1f}',
                 fontsize=8.3, bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#b0bec5', alpha=0.92))
    ax1.set_xlim(0.5, len(ds_list) + (0.95 if len(ds_list) > 1 else 0.85))
    ax1.grid(axis='y', which='both', linestyle='--', alpha=0.3)
    ax1.legend(loc='lower right', fontsize=8.3, framealpha=0.92)

    # Right: Empirical CDF
    for name, arr in zip(ds_list, arrays):
        meta = DATASET_META.get(name, {'legend': name, 'short': name, 'line_color': '#2471a3'})
        s = np.sort(arr)
        y = np.arange(1, len(s) + 1) / len(s) * 100.0
        step = max(1, len(s) // 2000)
        ax2.plot(s[::step], y[::step], linewidth=2.1, color=meta['line_color'], label=meta['legend'])
    ax2.axvline(20, color='#c0392b', linestyle='--', linewidth=1.3)
    ax2.axvline(200, color='#1b4f72', linestyle='-.', linewidth=1.3)
    ax2.axvspan(200, 2200, color='#aed6f1', alpha=0.18, label='Long-Tail Region (>=200)')
    ax2.set_xscale('log')
    ax2.set_xlim(1, 2200)
    ax2.set_ylim(0, 102)
    ax2.set_xticks([1, 5, 20, 50, 200, 500, 1500])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel('Historical Sequence Length L')
    ax2.set_ylabel('Cumulative Percentage of Test Rows (%)')
    ax2.set_title('(b) Empirical CDF & Window Truncation Coverage', fontsize=11, fontweight='bold')

    ge200_lines = [f'{name} >=200: {stats[name]["ge200"]:.1f}%' for name in ds_list]
    ref_arr = np.sort(arrays[0])
    ref_y200 = float((ref_arr <= 200).mean() * 100.0)
    ax2.annotate(
        'L=200 covers long-tail:\n' + '\n'.join(ge200_lines),
        xy=(200, ref_y200), xytext=(15, 68),
        fontsize=8.2, fontweight='bold', color='#1b4f72',
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#5dade2', alpha=0.95),
        arrowprops=dict(arrowstyle='->', color='#1b4f72', lw=1.2)
    )
    gt20_parts = [f'{DATASET_META.get(name, {"short": name})["short"]} {stats[name]["gt20"]:.1f}%' for name in ds_list]
    gt20_hdr = 'L=20 truncates >99%' if all(stats[n]['gt20'] > 99.0 for n in ds_list) else 'L=20 truncation (>20)'
    ax2.text(23, 36, f'{gt20_hdr}\n(' + ' / '.join(gt20_parts) + ')',
             fontsize=7.6, color='#922b21', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#e6b0aa', alpha=0.92))
    ax2.grid(True, which='both', linestyle='--', alpha=0.3)
    ax2.legend(loc='lower right', fontsize=8.3, framealpha=0.92)

    fig.tight_layout()
    out_path = os.path.join(out_dir, 'fig_dataset_dist.png')
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f'[Output] Saved {out_path}', flush=True)


if __name__ == '__main__':
    main()
