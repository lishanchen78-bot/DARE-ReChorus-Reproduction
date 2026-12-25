# -*- coding: UTF-8 -*-
"""
Generate fig_attn_heatmap_4panel.png:
4-panel normalized correlation heatmap on MINDCTR (d=64) comparing:
  (a) Ground-Truth Mutual Information (estimated from train split only)
  (b) TWIN (shared embeddings)
  (c) DARE (decoupled embeddings)
  (d) DARE-TI (decoupled + physical time-aware attention)
"""
import os
import sys
import pickle
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from helpers.ContextSeqReader import ContextSeqReader
from models.context_seq.DARE import DARECTR
from analysis.retrieval_ndcg import estimate_gt_mi_table, pos_to_bucket
from utils import utils


def load_dare_variant(corpus, dataset_name, data_dir, emb_size, extra_cli, ckpt_path, device, dropout=None):
    p = argparse.ArgumentParser()
    p = ContextSeqReader.parse_data_args(p)
    p = DARECTR.parse_model_args(p)
    cli = [
        '--dataset', dataset_name, '--path', data_dir, '--emb_size', str(emb_size),
        '--history_max', '200', '--retrieve_k', '20',
        '--include_item_features', '1', '--include_situation_features', '1', '--loss_n', 'BCE'
    ] + extra_cli
    a, _ = p.parse_known_args(cli)
    a.device = device
    a.num_neg = 0
    # Match run_rigorous_suite.py training config so MLP_Block layer indices align under strict=True
    a.dropout = (0.2 if dataset_name == 'ML_1MCTR' else 0.0) if dropout is None else float(dropout)
    a.l2 = 1e-4 if dataset_name == 'ML_1MCTR' else 1e-6
    m = DARECTR(a, corpus).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    m.load_state_dict(state, strict=True)
    m.eval()
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='MINDCTR')
    parser.add_argument('--emb_size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dropout', type=float, default=None,
                        help='Override MLP dropout used when constructing DARECTR (default: auto-match training config: 0.2 for ML_1MCTR, 0.0 for MINDCTR).')
    parser.add_argument('--max_rel_pos', type=int, default=10)
    parser.add_argument('--top_k_cats', type=int, default=8)
    parser.add_argument('--max_eval', type=int, default=20000)
    parser.add_argument('--data_dir', type=str,
                        default=os.path.abspath(os.path.join(SRC_DIR, '..', 'data')))
    parser.add_argument('--ckpt_dir', type=str,
                        default=os.path.abspath(os.path.join(SRC_DIR, '..', 'model', 'rigorous')))
    parser.add_argument('--out_dir', type=str,
                        default=os.path.abspath(os.path.join(SRC_DIR, '..', 'figures')))
    args = parser.parse_args()
    data_dir = os.path.abspath(args.data_dir)
    ckpt_dir = os.path.abspath(args.ckpt_dir)
    out_dir = os.path.abspath(args.out_dir)
    resolved_dropout = (0.2 if args.dataset == 'ML_1MCTR' else 0.0) if args.dropout is None else float(args.dropout)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[Input] dataset={args.dataset}, emb_size={args.emb_size}, seed={args.seed}, '
          f'dropout={resolved_dropout}, data_dir={data_dir}, ckpt_dir={ckpt_dir}', flush=True)

    pkl = os.path.join(data_dir, args.dataset, 'ContextSeqReader_context101.pkl')
    if os.path.exists(pkl):
        print(f'[Input] Loading cached corpus: {pkl}', flush=True)
        with open(pkl, 'rb') as f:
            corpus = pickle.load(f)
    else:
        p = argparse.ArgumentParser()
        p = ContextSeqReader.parse_data_args(p)
        ca, _ = p.parse_known_args(['--dataset', args.dataset, '--path', data_dir])
        ca.include_item_features = 1
        ca.include_situation_features = 1
        ca.include_user_features = 0
        corpus = ContextSeqReader(ca)

    cat_feat = [c for c in corpus.item_feature_names if 'genre' in c or 'category' in c][0]
    n_cats = corpus.feature_max[cat_feat]
    print(f'Estimating train-only GT MI table for {args.dataset} ({cat_feat}, {n_cats} cats)...', flush=True)
    mi_table = estimate_gt_mi_table(corpus, cat_feat, n_cats)

    ckpts = {
        'TWIN': (['--decouple', '0', '--time_interval_mode', '0'],
                 os.path.join(ckpt_dir, f'{args.dataset}__main{args.emb_size}__TWIN__emb{args.emb_size}__s{args.seed}.pt')),
        'DARE': (['--decouple', '1', '--time_interval_mode', '0'],
                 os.path.join(ckpt_dir, f'{args.dataset}__main{args.emb_size}__DARE__emb{args.emb_size}__s{args.seed}.pt')),
        'DARE-TI': (['--decouple', '1', '--time_interval_mode', '1'],
                    os.path.join(ckpt_dir, f'{args.dataset}__main{args.emb_size}__DARE_TI__emb{args.emb_size}__s{args.seed}.pt')),
    }
    models = {}
    for label, (cli, path) in ckpts.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f'Missing checkpoint for {label}: {path}')
        print(f'[Input] Loading {label} checkpoint (strict=True, dropout={resolved_dropout}): {path}', flush=True)
        models[label] = load_dare_variant(corpus, args.dataset, data_dir, args.emb_size, cli, path, device, dropout=resolved_dropout)

    ds = DARECTR.Dataset(models['DARE'], corpus, 'test')
    ds.model = models['DARE']
    dl = DataLoader(ds, batch_size=512, shuffle=False, num_workers=0, collate_fn=ds.collate_batch)

    max_rp = args.max_rel_pos
    rec_cats, rec_tgt = [], []
    rec_attn = {k: [] for k in models}
    n_seen = 0
    with torch.no_grad():
        for batch in dl:
            if n_seen >= args.max_eval:
                break
            batch = utils.batch_to_gpu(batch, device)
            h_cats = batch['history_' + cat_feat].cpu().numpy()
            t_cats = batch[cat_feat].squeeze(-1).cpu().numpy()
            lens = batch['lengths'].cpu().numpy()
            n_seen += len(lens)

            probs_map = {}
            for k, m in models.items():
                s = m(batch, return_analysis=True)['scores'].squeeze(1)
                probs_map[k] = torch.softmax(s, dim=-1).cpu().numpy()

            for i in range(len(lens)):
                L = int(lens[i])
                if L < max_rp:
                    continue
                idxs = [L - 1 - r for r in range(max_rp)]
                rec_cats.append(h_cats[i, idxs])
                rec_tgt.append(int(t_cats[i]))
                for k in models:
                    rec_attn[k].append(probs_map[k][i, idxs])

    rec_tgt = np.array(rec_tgt)
    rec_cats = np.array(rec_cats)
    vals, cnts = np.unique(rec_tgt, return_counts=True)
    target_c = int(vals[np.argmax(cnts)])
    sel = (rec_tgt == target_c)
    hc_sel = rec_cats[sel]

    u_cats, c_cnt = np.unique(hc_sel, return_counts=True)
    top_cats = [int(x) for x in u_cats[np.argsort(-c_cnt)][:args.top_k_cats]]
    if target_c not in top_cats:
        top_cats[0] = target_c
    else:
        top_cats.remove(target_c)
        top_cats = [target_c] + top_cats[:args.top_k_cats - 1]

    mats = {
        'GT': np.zeros((len(top_cats), max_rp)),
        'TWIN': np.zeros((len(top_cats), max_rp)),
        'DARE': np.zeros((len(top_cats), max_rp)),
        'DARE-TI': np.zeros((len(top_cats), max_rp)),
    }
    arr_map = {k: np.array(rec_attn[k])[sel] for k in models}
    for r_i, c in enumerate(top_cats):
        for p_i in range(max_rp):
            mats['GT'][r_i, p_i] = mi_table[target_c, pos_to_bucket(p_i + 1), c]
            m_ind = (hc_sel[:, p_i] == c)
            if m_ind.sum() > 0:
                for k in models:
                    mats[k][r_i, p_i] = arr_map[k][m_ind, p_i].mean()

    for k in mats:
        mx = mats[k].max()
        if mx > 0:
            mats[k] /= mx
        if k != 'GT':
            print(f'  {k:8s} pos1 mean={mats[k][:,0].mean():.3f}, pos10 mean={mats[k][:,-1].mean():.3f}, range=[{mats[k].min():.2f}, {mats[k].max():.2f}]')

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.3), sharey=True, constrained_layout=True)
    titles = [
        f'(a) GT Mutual Info (Cat={target_c}*)',
        '(b) TWIN (Shared)',
        '(c) DARE (Decoupled)',
        '(d) DARE-TI (Time-Aware)',
    ]
    for ax, key, ttl in zip(axes, ['GT', 'TWIN', 'DARE', 'DARE-TI'], titles):
        mat = mats[key]
        im = ax.imshow(mat, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
        ax.set_title(ttl, fontsize=11, fontweight='bold')
        ax.set_xlabel('Target-Relative Position')
        ax.set_xticks(range(max_rp))
        ax.set_xticklabels(range(1, max_rp + 1))
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center',
                        color='white' if mat[i, j] > 0.55 else 'black', fontsize=7.0)
    axes[0].set_ylabel('Top News Categories' if args.dataset == 'MINDCTR' else 'Top Movie Categories')
    axes[0].set_yticks(range(len(top_cats)))
    axes[0].set_yticklabels([f'{c}*' if c == target_c else str(c) for c in top_cats])
    fig.colorbar(im, ax=axes, shrink=0.88, pad=0.015, label='Normalized Attention / MI Score')

    out_path = os.path.join(out_dir, 'fig_attn_heatmap_4panel.png')
    fig.savefig(out_path, dpi=240)
    plt.close(fig)
    print(f'[Output] Saved {out_path} (dataset={args.dataset}, target_cat={target_c}, n_samples={int(sel.sum())})')


if __name__ == '__main__':
    main()
