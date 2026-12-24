# -*- coding: UTF-8 -*-
"""
Generate fig_dataset_dist.png: test-set user history sequence length distributions
(violin + box plot & empirical CDF) strictly from ML_1MCTR and MINDCTR datasets.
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


def load_test_lengths(data_dir, dataset_name):
    pkl = os.path.join(data_dir, dataset_name, 'ContextSeqReader_context101.pkl')
    if os.path.exists(pkl):
        with open(pkl, 'rb') as f:
            corpus = pickle.load(f)
    else:
        p = argparse.ArgumentParser()
        p = ContextSeqReader.parse_data_args(p)
        a, _ = p.parse_known_args(['--dataset', dataset_name, '--path', data_dir])
        a.include_item_features = 1
        a.include_situation_features = 1
        a.include_user_features = 0
        corpus = ContextSeqReader(a)
    pos = corpus.data_df['test']['position'].to_numpy(dtype=np.int64)
    return pos[pos > 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str,
                        default=os.path.abspath(os.path.join(SRC_DIR, '..', 'data')))
    parser.add_argument('--out_dir', type=str,
                        default=os.path.abspath(os.path.join(SRC_DIR, '..', 'figures')))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ml = load_test_lengths(args.data_dir, 'ML_1MCTR')
    md = load_test_lengths(args.data_dir, 'MINDCTR')

    stats = {}
    for name, arr in [('ML_1MCTR', ml), ('MINDCTR', md)]:
        stats[name] = {
            'n': len(arr),
            'mean': float(arr.mean()),
            'median': float(np.median(arr)),
            'ge200': float((arr >= 200).mean() * 100.0),
            'gt20': float((arr > 20).mean() * 100.0),
        }
        print(f'{name}: N={stats[name]["n"]:,}, mean={stats[name]["mean"]:.2f}, '
              f'median={stats[name]["median"]:.1f}, >=200={stats[name]["ge200"]:.2f}%, >20={stats[name]["gt20"]:.2f}%')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Left: violin + boxplot (log scale)
    vp = ax1.violinplot([ml, md], positions=[1, 2], widths=0.68, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(vp['bodies'], ['#5B84B1', '#45B39D']):
        body.set_facecolor(col)
        body.set_edgecolor('#2c3e50')
        body.set_alpha(0.45)
        body.set_linewidth(0.8)

    bp = ax1.boxplot([ml, md], positions=[1, 2], widths=0.22, patch_artist=True,
                     showfliers=False, medianprops=dict(color='#c0392b', linewidth=2.0),
                     whiskerprops=dict(color='#2c3e50'), capprops=dict(color='#2c3e50'))
    for patch, col in zip(bp['boxes'], ['#5B84B1', '#45B39D']):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)

    ax1.axhline(20, color='#c0392b', linestyle='--', linewidth=1.3, label='Short Window (L=20)')
    ax1.axhline(200, color='#1b4f72', linestyle='-.', linewidth=1.3, label='Long Window (L=200)')
    ax1.set_yscale('log')
    ax1.set_ylim(1, 2500)
    ax1.set_yticks([1, 5, 20, 50, 200, 500, 1500])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xticks([1, 2])
    ax1.set_xticklabels([
        f'ML_1MCTR\n(Test N={stats["ML_1MCTR"]["n"]:,})',
        f'MINDCTR\n(Test N={stats["MINDCTR"]["n"]:,})',
    ], fontweight='bold')
    ax1.set_ylabel('User History Length (Log Scale)')
    ax1.set_title('(a) Test Sequence Length Density (Violin + Box)', fontsize=11, fontweight='bold')
    ax1.text(1.36, stats['ML_1MCTR']['median'] * 1.15,
             f'Median: {stats["ML_1MCTR"]["median"]:.0f}\nMean: {stats["ML_1MCTR"]["mean"]:.1f}',
             fontsize=8.3, bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#b0bec5', alpha=0.92))
    ax1.text(2.36, stats['MINDCTR']['median'] * 1.05,
             f'Median: {stats["MINDCTR"]["median"]:.0f}\nMean: {stats["MINDCTR"]["mean"]:.1f}',
             fontsize=8.3, bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#b0bec5', alpha=0.92))
    ax1.set_xlim(0.5, 2.95)
    ax1.grid(axis='y', which='both', linestyle='--', alpha=0.3)
    ax1.legend(loc='lower right', fontsize=8.3, framealpha=0.92)

    # Right: Empirical CDF
    for name, arr, col in [('ML_1MCTR Movies', ml, '#2471a3'), ('MINDCTR News', md, '#1e8449')]:
        s = np.sort(arr)
        y = np.arange(1, len(s) + 1) / len(s) * 100.0
        step = max(1, len(s) // 2000)
        ax2.plot(s[::step], y[::step], linewidth=2.1, color=col, label=name)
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
    ax2.annotate(
        f'L=200 covers long-tail:\nML_1MCTR >=200: {stats["ML_1MCTR"]["ge200"]:.1f}%\nMINDCTR >=200: {stats["MINDCTR"]["ge200"]:.1f}%',
        xy=(200, 44.5), xytext=(15, 68),
        fontsize=8.2, fontweight='bold', color='#1b4f72',
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#5dade2', alpha=0.95),
        arrowprops=dict(arrowstyle='->', color='#1b4f72', lw=1.2)
    )
    ax2.text(23, 36, f'L=20 truncates >99%\n(ML {stats["ML_1MCTR"]["gt20"]:.1f}% / MIND {stats["MINDCTR"]["gt20"]:.1f}%)',
             fontsize=7.6, color='#922b21', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#e6b0aa', alpha=0.92))
    ax2.grid(True, which='both', linestyle='--', alpha=0.3)
    ax2.legend(loc='lower right', fontsize=8.3, framealpha=0.92)

    fig.tight_layout()
    out_path = os.path.join(args.out_dir, 'fig_dataset_dist.png')
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print('Saved', out_path)


if __name__ == '__main__':
    main()
