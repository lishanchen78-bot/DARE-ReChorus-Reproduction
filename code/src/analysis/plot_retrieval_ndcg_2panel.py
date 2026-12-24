# -*- coding: UTF-8 -*-
"""
Generate fig4_retrieval_ndcg.png (2-panel side-by-side Retrieval NDCG@K curves)
strictly from retrieval_ndcg_results.json produced by analysis/retrieval_ndcg.py --save_json.
"""
import os
import json
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
plt.rcParams['font.size'] = 10

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
DEFAULT_JSON = os.path.join(BASE_DIR, 'retrieval_ndcg_results.json')
DEFAULT_OUT = os.path.join(BASE_DIR, 'figures')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ndcg_json', type=str, default=DEFAULT_JSON)
    parser.add_argument('--out_dir', type=str, default=DEFAULT_OUT)
    parser.add_argument('--emb_size', type=int, default=16)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.ndcg_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    panels = [
        (f'ML_1MCTR_emb{args.emb_size}', f'(a) ML_1MCTR Retrieval NDCG@K (d={args.emb_size})'),
        (f'MINDCTR_emb{args.emb_size}', f'(b) MINDCTR Retrieval NDCG@K (d={args.emb_size})'),
    ]
    panels = [(k, ttl) for k, ttl in panels if k in data]
    if not panels:
        raise ValueError(f'No matching emb={args.emb_size} keys found in {args.ndcg_json}')

    palette = [
        ('DARE-TI', 'DARE-TI (Ours)', '#1b7837', 'D', '-'),
        ('DARE', 'DARE', '#2ecc71', 'o', '-'),
        ('TWIN-4E', 'TWIN-4E', '#9b59b6', 'v', '-.'),
        ('TWIN', 'TWIN (Shared)', '#e74c3c', 's', '-'),
        ('DIN', 'DIN', '#3498db', '^', '--'),
        ('TWIN w/ proj.', 'TWIN w/ proj.', '#e67e22', 'x', ':'),
    ]
    ks = [5, 10, 15, 20]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.1 * len(panels), 4.1), squeeze=False)
    for idx, (pkey, ttl) in enumerate(panels):
        ax = axes[0, idx]
        rec = data[pkey]
        for kname, label, col, mk, ls in palette:
            if kname not in rec:
                continue
            vals = [float(rec[kname][f'NDCG@{k}']) for k in ks]
            ax.plot(ks, vals, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.5, color=col, label=label)
        ax.set_xticks(ks)
        ax.set_xlabel('Number of Retrieved Behaviors (K)')
        ax.set_ylabel('Retrieval NDCG@K (vs. GT Mutual Info)')
        ax.set_title(ttl, fontsize=11, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels),
               bbox_to_anchor=(0.5, -0.02), fontsize=8.8, frameon=True)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    out_path = os.path.join(args.out_dir, 'fig4_retrieval_ndcg.png')
    fig.savefig(out_path, dpi=240, bbox_inches='tight')
    plt.close(fig)
    print('Saved', out_path)


if __name__ == '__main__':
    main()
