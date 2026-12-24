# -*- coding: UTF-8 -*-
"""
Extra ReChorus built-in CTR baseline runner:
  - Non-sequential Context-CTR: DeepFM, DCNv2, FinalMLP
  - Audited long-sequence retrieval: ETA, SDIM (with right-padding mask fix)
Matches the exact hyperparameters & results in extra_baselines_results.csv.
"""
import os
import gc
import csv
import sys
import time
import pickle
import logging
import argparse
import torch

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from main import parse_global_args
from helpers.ContextReader import ContextReader
from helpers.ContextSeqReader import ContextSeqReader
from helpers.CTRRunner import CTRRunner
from models.context.DeepFM import DeepFMCTR
from models.context.DCNv2 import DCNv2CTR
from models.context.FinalMLP import FinalMLPCTR
from models.context_seq.ETA import ETACTR
from models.context_seq.SDIM import SDIMCTR
from utils import utils

DATA_DIR = os.path.abspath(os.path.join(SRC_DIR, '..', 'data'))
CKPT_DIR = os.path.abspath(os.path.join(SRC_DIR, '..', 'model', 'rigorous'))
OUT_CSV = os.path.abspath(os.path.join(SRC_DIR, '..', 'extra_baselines_results.csv'))
os.makedirs(CKPT_DIR, exist_ok=True)

MODEL_MAP = {
    'DeepFM': (DeepFMCTR, 'ctx'),
    'DCNv2': (DCNv2CTR, 'ctx'),
    'FinalMLP': (FinalMLPCTR, 'ctx'),
    'ETA': (ETACTR, 'seq'),
    'SDIM': (SDIMCTR, 'seq'),
}


def load_reader(ds, kind):
    cls = ContextSeqReader if kind == 'seq' else ContextReader
    prefix = 'ContextSeqReader' if kind == 'seq' else 'ContextReader'
    pkl = os.path.join(DATA_DIR, ds, f'{prefix}_context101.pkl')
    if os.path.exists(pkl):
        with open(pkl, 'rb') as f:
            return pickle.load(f)
    p = argparse.ArgumentParser()
    p = cls.parse_data_args(p)
    a, _ = p.parse_known_args(['--dataset', ds, '--path', DATA_DIR])
    a.include_item_features = 1
    a.include_situation_features = 1
    a.include_user_features = 0
    corpus = cls(a)
    with open(pkl, 'wb') as f:
        pickle.dump(corpus, f)
    return corpus


def build_jobs(ds, kind):
    is_ml = (ds == 'ML_1MCTR')
    l2 = '1e-4' if is_ml else '1e-6'
    dp = '0.2' if is_ml else '0.0'
    fs2 = 'i_genre_c,i_title_c' if is_ml else 'i_category_c,i_subcategory_c'
    jobs = []
    for suite, emb, seeds in [('main16', 16, (0, 1, 2)), ('main64', 64, (0,))]:
        for s in seeds:
            if kind == 'ctx':
                jobs.append((suite, 'DeepFM', emb, s, [
                    '--lr', '1e-3', '--l2', l2, '--dropout', dp, '--layers', '[256,128]'
                ]))
                jobs.append((suite, 'DCNv2', emb, s, [
                    '--lr', '1e-3', '--l2', l2, '--layers', '[256,256]',
                    '--cross_layer_num', '3', '--mixed', '0', '--structure', 'parallel',
                    '--low_rank', '32', '--expert_num', '1'
                ]))
                jobs.append((suite, 'FinalMLP', emb, s, [
                    '--lr', '2e-3', '--l2', l2, '--use_fs', '1',
                    '--fs1_context', 'c_hour_c,c_weekday_c,c_period_c,c_day_f',
                    '--fs2_context', fs2,
                    '--mlp1_hidden_units', '[64]', '--mlp2_hidden_units', '[64,64]',
                    '--fs_hidden_units', '[128,64]'
                ]))
            else:
                jobs.append((suite, 'ETA', emb, s, [
                    '--history_max', '200', '--recent_k', '20', '--retrieval_k', '20',
                    '--attention_dim', str(emb), '--lr', '1e-3', '--l2', l2, '--net_dropout', dp
                ]))
                jobs.append((suite, 'SDIM', emb, s, [
                    '--history_max', '200', '--recent_k', '20',
                    '--attention_dim', str(emb), '--lr', '1e-3', '--l2', l2, '--net_dropout', dp
                ]))
    return jobs


def run_one(corpus, ds, suite, tag, emb, seed, extra_cli, epochs=8, early_stop=2):
    utils.init_seed(seed)
    cls, kind = MODEL_MAP[tag]
    p = argparse.ArgumentParser()
    p = parse_global_args(p)
    p = (ContextSeqReader if kind == 'seq' else ContextReader).parse_data_args(p)
    p = CTRRunner.parse_runner_args(p)
    p = cls.parse_model_args(p)

    base = [
        '--dataset', ds, '--path', DATA_DIR, '--num_neg', '0',
        '--batch_size', '2048', '--eval_batch_size', '4096',
        '--metric', 'AUC,LOG_LOSS', '--main_metric', 'AUC',
        '--epoch', str(epochs), '--early_stop', str(early_stop),
        '--num_workers', '0', '--gpu', '0', '--random_seed', str(seed),
        '--loss_n', 'BCE', '--emb_size', str(emb),
    ]
    args, _ = p.parse_known_args(base + extra_cli)
    args.include_item_features = 1
    args.include_situation_features = 1
    args.include_user_features = 0
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = os.path.join(CKPT_DIR, f'{ds}__{suite}__{tag}__emb{emb}__s{seed}.pt')
    args.model_path = ckpt
    args.log_file = os.path.join(CKPT_DIR, 'extra_runner.log')

    model = cls(args, corpus).to(args.device)
    data_dict = {}
    for ph in ['train', 'dev', 'test']:
        data_dict[ph] = cls.Dataset(model, corpus, ph)
        data_dict[ph].prepare()

    runner = CTRRunner(args)
    t0 = time.time()
    runner.train(data_dict)
    train_s = time.time() - t0
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=args.device, weights_only=True))
    dev_res = runner.evaluate(data_dict['dev'], runner.topk, runner.metrics)
    test_res = runner.evaluate(data_dict['test'], runner.topk, runner.metrics)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    del model, data_dict, runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        'suite': suite, 'dataset': ds, 'emb_size': emb, 'model': tag, 'seed': seed,
        'dev_AUC': round(dev_res['AUC'], 5), 'dev_LOG_LOSS': round(dev_res['LOG_LOSS'], 5),
        'test_AUC': round(test_res['AUC'], 5), 'test_LOG_LOSS': round(test_res['LOG_LOSS'], 5),
        'train_s': round(train_s, 2), 'n_params': n_params
    }


def main():
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', type=str, default='ML_1MCTR,MINDCTR')
    parser.add_argument('--out_csv', type=str, default=OUT_CSV)
    parser.add_argument('--overwrite', action='store_true',
                        help='Ignore existing rows in out_csv and rerun all jobs.')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--early_stop', type=int, default=2)
    args = parser.parse_args()

    out_csv = os.path.abspath(args.out_csv)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    done = set()
    fields = [
        'suite', 'dataset', 'emb_size', 'model', 'seed',
        'dev_AUC', 'dev_LOG_LOSS', 'test_AUC', 'test_LOG_LOSS', 'train_s', 'n_params'
    ]
    if (not args.overwrite) and os.path.exists(out_csv):
        with open(out_csv, 'r', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                done.add((r['dataset'], r['suite'], r['model'], int(r['emb_size']), int(r['seed'])))
        if done:
            print(f'[Resume] Loaded {len(done)} completed jobs from {out_csv}. Pass --overwrite to rerun all.', flush=True)

    mode = 'w' if (args.overwrite or not os.path.exists(out_csv)) else 'a'
    with open(out_csv, mode, newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if mode == 'w':
            w.writeheader()
            f.flush()

        for ds in args.datasets.split(','):
            ds = ds.strip()
            if not ds:
                continue
            for kind, tag_prefix in [('ctx', 'CTX'), ('seq', 'SEQ')]:
                corpus = load_reader(ds, kind)
                jobs = build_jobs(ds, kind)
                for suite, tag, emb, s, cli in jobs:
                    key = (ds, suite, tag, emb, s)
                    if key in done:
                        print(f'[{tag_prefix}] SKIP (already done): {key}', flush=True)
                        continue
                    res = run_one(corpus, ds, suite, tag, emb, s, cli,
                                  epochs=args.epochs, early_stop=args.early_stop)
                    w.writerow(res)
                    f.flush()
                    print(f'[{tag_prefix}] {ds} | {suite} | {tag} (emb={emb}, s={s}) -> '
                          f'AUC={res["test_AUC"]:.4f}, LL={res["test_LOG_LOSS"]:.4f}, '
                          f'params={res["n_params"]} ({res["train_s"]:.1f}s)', flush=True)
                del corpus
                gc.collect()

    print('ALL EXTRA BASELINES COMPLETE!', flush=True)


if __name__ == '__main__':
    main()
