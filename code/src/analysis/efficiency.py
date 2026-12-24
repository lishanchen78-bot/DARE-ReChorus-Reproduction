# -*- coding: UTF-8 -*-
"""
Clean zero-spill single-batch GPU inference latency benchmark (B=1024, L=200)
across DARE (d_Repr=64, d_Att in {64, 32, 16, 8}) and TWIN (d in {64, 32, 16, 8}).
Saves results to ../../latency_results.csv so plot_final_figures.py can read real measurements.
"""
import os
import sys
import csv
import argparse
import torch

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from helpers.ContextSeqReader import ContextSeqReader
from models.context_seq.DARE import DARECTR
from utils import utils


def benchmark_datasets(datasets=('ML_1MCTR', 'MINDCTR'), batch_size=1024, warmup=10, reps=100, out_csv=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_path = os.path.abspath(os.path.join(SRC_DIR, '..', 'data'))
    if out_csv is None:
        out_csv = os.path.abspath(os.path.join(SRC_DIR, '..', 'latency_results.csv'))

    configs = [
        ('DARE_64_64', 1, 64, 64),
        ('DARE_64_32', 1, 64, 32),
        ('DARE_64_16', 1, 64, 16),
        ('DARE_64_8',  1, 64, 8),
        ('TWIN_64',    0, 64, 64),
        ('TWIN_32',    0, 32, 32),
        ('TWIN_16',    0, 16, 16),
        ('TWIN_8',     0, 8,  8),
    ]

    rows = []
    for ds_name in datasets:
        p = argparse.ArgumentParser()
        p = ContextSeqReader.parse_data_args(p)
        p = DARECTR.parse_model_args(p)
        a, _ = p.parse_known_args([
            '--dataset', ds_name, '--path', data_path, '--emb_size', '64',
            '--history_max', '200', '--retrieve_k', '20',
            '--include_item_features', '1', '--include_situation_features', '1', '--loss_n', 'BCE'
        ])
        a.device = device
        a.num_neg = 0
        a.dropout = 0.0
        a.l2 = 0.0
        corpus = ContextSeqReader(a)
        print(f'\n=== Clean GPU Inference Latency ({ds_name}, B={batch_size}, L=200, reps={reps}) ===')
        for label, dec, d_rep, d_att in configs:
            a.decouple = dec
            a.emb_size = d_rep
            a.attn_emb_size = d_att
            m = DARECTR(a, corpus).to(device)
            m.eval()
            ds = DARECTR.Dataset(m, corpus, 'test')
            ds.model = m
            bs = min(batch_size, len(ds))
            b = utils.batch_to_gpu(ds.__getitems__(list(range(bs))), device)
            with torch.no_grad():
                for _ in range(warmup):
                    m(b)
            if device.type == 'cuda':
                torch.cuda.synchronize()
                st = torch.cuda.Event(enable_timing=True)
                en = torch.cuda.Event(enable_timing=True)
                st.record()
                with torch.no_grad():
                    for _ in range(reps):
                        m(b)
                en.record()
                torch.cuda.synchronize()
                ms = st.elapsed_time(en) / reps
            else:
                import time
                t0 = time.perf_counter()
                with torch.no_grad():
                    for _ in range(reps):
                        m(b)
                ms = (time.perf_counter() - t0) * 1000.0 / reps
            print(f'  {label:12s}: {ms:.3f} ms / {bs}-batch')
            rows.append({
                'dataset': ds_name, 'config': label, 'decouple': dec,
                'd_repr': d_rep, 'd_att': d_att, 'batch_size': bs,
                'latency_ms': round(ms, 3),
                'device': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu',
            })
            del m, b
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'config', 'decouple', 'd_repr', 'd_att', 'batch_size', 'latency_ms', 'device'])
        w.writeheader()
        w.writerows(rows)
    print(f'\nSaved latency results to {out_csv}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', type=str, default='ML_1MCTR,MINDCTR')
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--reps', type=int, default=100)
    parser.add_argument('--out_csv', type=str, default=None)
    args = parser.parse_args()
    ds_list = [x.strip() for x in args.datasets.split(',') if x.strip()]
    benchmark_datasets(datasets=ds_list, batch_size=args.batch_size, reps=args.reps, out_csv=args.out_csv)
