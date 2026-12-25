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
    parser.add_argument('--datasets', type=str, default=None,
                        help='Comma-separated datasets to plot, e.g. ML_1MCTR (default: auto-detect from JSON).')
    parser.add_argument('--out_dir', type=str, default=DEFAULT_OUT)
    parser.add_argument('--emb_size', type=int, default=16)
    args = parser.parse_args()
    ndcg_path = os.path.abspath(args.ndcg_json)
    out_dir = os.path.abspath(args.out_dir)
    if not os.path.exists(ndcg_path):
        raise FileNotFoundError(f'Missing NDCG JSON file: {ndcg_path}')
    os.makedirs(out_dir, exist_ok=True)
    print(f'[Input] ndcg_json={ndcg_path} | emb_size={args.emb_size}', flush=True)

    with open(ndcg_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    all_specs = [
        ('ML_1MCTR', f'ML_1MCTR_emb{args.emb_size}', f'ML_1MCTR Retrieval NDCG@K (d={args.emb_size})'),
        ('MINDCTR', f'MINDCTR_emb{args.emb_size}', f'MINDCTR Retrieval NDCG@K (d={args.emb_size})'),
    ]
    if args.datasets is not None:
        req = [x.strip() for x in args.datasets.split(',') if x.strip()]
        if not req:
            raise ValueError('--datasets was provided but contained no dataset names.')
        spec_map = {ds: (k, ttl) for ds, k, ttl in all_specs}
        panels = []
        for ds in req:
            if ds not in spec_map or spec_map[ds][0] not in data:
                raise ValueError(
                    f'Requested dataset "{ds}" (key={ds}_emb{args.emb_size}) not found in {ndcg_path} '
                    f'(available keys: {sorted(data.keys())}).'
                )
            panels.append(spec_map[ds])
    else:
        panels = [(k, ttl) for _, k, ttl in all_specs if k in data]
    if not panels:
        raise ValueError(f'No matching emb={args.emb_size} keys found in {ndcg_path}')
    if len(panels) == 2:
        panels = [(panels[0][0], f'(a) {panels[0][1]}'), (panels[1][0], f'(b) {panels[1][1]}')]
    print(f'[Config] panels={[p[0] for p in panels]} | out_dir={out_dir}', flush=True)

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
    out_path = os.path.join(out_dir, 'fig4_retrieval_ndcg.png')
    fig.savefig(out_path, dpi=240, bbox_inches='tight')
    plt.close(fig)
    print(f'[Output] Saved {out_path}', flush=True)


if __name__ == '__main__':
    main()
