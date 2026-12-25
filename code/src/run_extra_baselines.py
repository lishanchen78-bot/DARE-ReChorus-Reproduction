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

MODEL_MAP = {
    'DeepFM': (DeepFMCTR, 'ctx'),
    'DCNv2': (DCNv2CTR, 'ctx'),
    'FinalMLP': (FinalMLPCTR, 'ctx'),
    'ETA': (ETACTR, 'seq'),
    'SDIM': (SDIMCTR, 'seq'),
}

LEGACY_FIELDS = [
    'suite', 'dataset', 'emb_size', 'model', 'seed',
    'dev_AUC', 'dev_LOG_LOSS', 'test_AUC', 'test_LOG_LOSS', 'train_s', 'n_params'
]
NEW_FIELDS = [
    'suite', 'dataset', 'emb_size', 'model', 'seed', 'optimizer',
    'dev_AUC', 'dev_LOG_LOSS', 'test_AUC', 'test_LOG_LOSS', 'train_s', 'n_params'
]
SUPPORTED_OPTIMIZERS = ('Adam', 'AdamW', 'SGD')


def resolve_optimizer_class(optimizer_name):
    name = (optimizer_name or '').strip()
    if name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(
            f'Unsupported optimizer {optimizer_name!r} for this runner '
            '(dense gradients, lr and weight_decay, step without a closure). '
            f'Choose one of: {", ".join(SUPPORTED_OPTIMIZERS)}.'
        )
    return name, getattr(torch.optim, name)


def resolve_output_path(requested, optimizer_name):
    if requested is None:
        if optimizer_name == 'Adam':
            return OUT_CSV
        return os.path.join(os.path.dirname(OUT_CSV), f'extra_baselines_{optimizer_name.lower()}_rerun.csv')
    if not requested.strip():
        raise ValueError('--out_csv requires a file path.')
    return os.path.abspath(requested)


def _is_bundled_path(path):
    # Resolve Windows case, relative aliases and links, including hard links.
    if os.path.normcase(os.path.realpath(path)) == os.path.normcase(os.path.realpath(OUT_CSV)):
        return True
    return os.path.exists(path) and os.path.exists(OUT_CSV) and os.path.samefile(path, OUT_CSV)


def resolve_ckpt_dir_and_path(ds, suite, tag, emb, seed, optimizer_name):
    if optimizer_name == 'Adam':
        # Preserve legacy Adam checkpoint paths for backward compatibility with bundled records.
        ckpt_dir = CKPT_DIR
        ckpt_name = f'{ds}__{suite}__{tag}__emb{emb}__s{seed}.pt'
    else:
        opt_slug = optimizer_name.lower()
        ckpt_dir = os.path.join(os.path.dirname(CKPT_DIR), f'rigorous_opt_{opt_slug}')
        ckpt_name = f'{ds}__{suite}__{tag}__emb{emb}__s{seed}__opt_{opt_slug}.pt'
    return ckpt_dir, os.path.join(ckpt_dir, ckpt_name)


def _dataset_exists(ds, kind):
    prefix = 'ContextSeqReader' if kind == 'seq' else 'ContextReader'
    ds_dir = os.path.join(DATA_DIR, ds)
    if os.path.exists(os.path.join(ds_dir, f'{prefix}_context101.pkl')):
        return True
    return all(os.path.exists(os.path.join(ds_dir, fn)) for fn in ('train.csv', 'dev.csv', 'test.csv'))


def _load_resume_state(out_csv, optimizer_name, overwrite):
    bundled = _is_bundled_path(out_csv)
    if bundled and optimizer_name != 'Adam':
        raise ValueError(f'{out_csv} is reserved for Adam. Use a new --out_csv for {optimizer_name}.')
    if not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0:
        return set(), NEW_FIELDS, 'w'

    # Overwrite changes the job selection only after the whole table has passed validation.
    done = set()
    try:
        with open(out_csv, 'r', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, strict=True)
            fields = reader.fieldnames
            legacy = fields == LEGACY_FIELDS
            if legacy:
                if not bundled or optimizer_name != 'Adam':
                    raise ValueError('legacy CSV without optimizer is trusted only at the bundled Adam path')
            elif not fields or sorted(fields) != sorted(NEW_FIELDS):
                raise ValueError('invalid header: missing, duplicate or unexpected columns')

            for row in reader:
                line = reader.line_num
                owner = 'Adam' if legacy else (row['optimizer'] or '').strip()
                if owner != optimizer_name:
                    raise ValueError(f'line {line}: optimizer={owner!r}, expected {optimizer_name!r}')
                if None in row or any(not (value or '').strip() for value in row.values()):
                    raise ValueError(f'line {line}: incomplete or malformed result')
                done.add((row['dataset'], row['suite'], row['model'],
                          int(row['emb_size']), int(row['seed']), owner))
            if not done:
                raise ValueError('no result rows to identify the optimizer')
    except (ValueError, csv.Error) as exc:
        raise ValueError(f'Cannot write {out_csv}: {exc}. Use a new --out_csv.') from exc

    if overwrite:
        return set(), NEW_FIELDS, 'w'
    print(f'[Resume] Loaded {len(done)} completed {optimizer_name} job(s) from {out_csv}.', flush=True)
    return done, fields, 'a'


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


def run_one(corpus, ds, suite, tag, emb, seed, extra_cli, epochs=8, early_stop=2, optimizer='Adam'):
    optimizer_name, _ = resolve_optimizer_class(optimizer)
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
        '--loss_n', 'BCE', '--emb_size', str(emb), '--optimizer', optimizer_name,
    ]
    args, _ = p.parse_known_args(base + extra_cli)
    if args.optimizer != optimizer_name:
        raise ValueError('extra_cli cannot override the validated optimizer.')
    args.include_item_features = 1
    args.include_situation_features = 1
    args.include_user_features = 0
    args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_dir, ckpt = resolve_ckpt_dir_and_path(ds, suite, tag, emb, seed, optimizer_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    args.model_path = ckpt
    args.log_file = os.path.join(ckpt_dir, 'extra_runner.log')
    print(f'[Run] {ds} | {suite} | {tag} (emb={emb}, s={seed}, opt={optimizer_name}) -> ckpt={ckpt}', flush=True)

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
        model.load_state_dict(torch.load(ckpt, map_location=args.device, weights_only=True), strict=True)
    dev_res = runner.evaluate(data_dict['dev'], runner.topk, runner.metrics)
    test_res = runner.evaluate(data_dict['test'], runner.topk, runner.metrics)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    del model, data_dict, runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        'suite': suite, 'dataset': ds, 'emb_size': emb, 'model': tag, 'seed': seed,
        'optimizer': optimizer_name,
        'dev_AUC': round(dev_res['AUC'], 5), 'dev_LOG_LOSS': round(dev_res['LOG_LOSS'], 5),
        'test_AUC': round(test_res['AUC'], 5), 'test_LOG_LOSS': round(test_res['LOG_LOSS'], 5),
        'train_s': round(train_s, 2), 'n_params': n_params
    }


def main():
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', type=str, default='ML_1MCTR,MINDCTR')
    parser.add_argument('--out_csv', help=(
        'Defaults under code/: Adam uses extra_baselines_results.csv (reserved for Adam); '
        'AdamW and SGD use extra_baselines_<lowercase optimizer>_rerun.csv. '
        'Legacy tables without optimizer are accepted only at the bundled Adam path.'))
    parser.add_argument('--overwrite', action='store_true', help=(
        'Replace the entire compatible same-optimizer table with selected jobs. '
        'Mixed, ambiguous or foreign tables require a new --out_csv, even with --overwrite.'))
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--early_stop', type=int, default=2)
    parser.add_argument('--optimizer', type=str, default='Adam',
                        help=f'Supported: {", ".join(SUPPORTED_OPTIMIZERS)}. Default Adam keeps '
                             'model/rigorous/; others use model/rigorous_opt_<opt>/.')
    parser.add_argument('--models', type=str, default=None,
                        help='Optional comma-separated model subset, e.g. ETA,SDIM.')
    args = parser.parse_args()

    # Validate ALL arguments, model/optimizer names, datasets, and output compatibility BEFORE touching out_csv.
    optimizer_name, _ = resolve_optimizer_class(args.optimizer)
    if args.epochs <= 0:
        raise ValueError(f'--epochs must be positive, got {args.epochs}.')
    if args.early_stop < 0:
        raise ValueError(f'--early_stop must be non-negative, got {args.early_stop}.')

    datasets = [x.strip() for x in args.datasets.split(',') if x.strip()]
    if not datasets:
        raise ValueError('--datasets contained no dataset names.')

    selected_models = None
    if args.models is not None:
        selected_models = {x.strip() for x in args.models.split(',') if x.strip()}
        if not selected_models:
            raise ValueError('--models was provided but contained no model names.')
        unknown = selected_models - set(MODEL_MAP.keys())
        if unknown:
            raise ValueError(f'Unknown model(s) in --models: {sorted(unknown)} (valid: {sorted(MODEL_MAP.keys())})')

    planned_groups = []
    for ds in datasets:
        for kind, tag_prefix in [('ctx', 'CTX'), ('seq', 'SEQ')]:
            jobs = build_jobs(ds, kind)
            if selected_models is not None:
                jobs = [j for j in jobs if j[1] in selected_models]
            if not jobs:
                continue
            if not _dataset_exists(ds, kind):
                raise FileNotFoundError(
                    f'Dataset {ds} ({kind}) is missing or incomplete under {DATA_DIR}.'
                )
            planned_groups.append((ds, kind, tag_prefix, jobs))
    if not planned_groups:
        raise ValueError('No matching jobs to run.')

    out_csv = resolve_output_path(args.out_csv, optimizer_name)
    if os.path.isdir(out_csv):
        raise ValueError(f'--out_csv points to a directory, not a file: {out_csv}')
    done, write_fields, mode = _load_resume_state(out_csv, optimizer_name, args.overwrite)
    ckpt_dir_preview, _ = resolve_ckpt_dir_and_path(datasets[0], 'main16', 'ETA', 16, 0, optimizer_name)
    print(f'[Config] optimizer={optimizer_name} | ckpt_dir={ckpt_dir_preview} | out_csv={out_csv} | '
          f'mode={mode} | overwrite={args.overwrite} | jobs={sum(len(g[3]) for g in planned_groups)}', flush=True)

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, mode, newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=write_fields)
        if mode == 'w':
            w.writeheader()
            f.flush()

        for ds, kind, tag_prefix, jobs in planned_groups:
            pending = [j for j in jobs if (ds, j[0], j[1], j[2], j[3], optimizer_name) not in done]
            for j in jobs:
                key = (ds, j[0], j[1], j[2], j[3], optimizer_name)
                if key in done:
                    print(f'[{tag_prefix}] SKIP (already done): {key}', flush=True)
            if not pending:
                continue
            corpus = load_reader(ds, kind)
            for suite, tag, emb, s, cli in pending:
                res = run_one(corpus, ds, suite, tag, emb, s, cli,
                              epochs=args.epochs, early_stop=args.early_stop,
                              optimizer=optimizer_name)
                row_to_write = {k: res[k] for k in write_fields}
                w.writerow(row_to_write)
                f.flush()
                done.add((ds, suite, tag, emb, s, optimizer_name))
                print(f'[{tag_prefix}] {ds} | {suite} | {tag} (emb={emb}, s={s}, opt={optimizer_name}) -> '
                      f'AUC={res["test_AUC"]:.4f}, LL={res["test_LOG_LOSS"]:.4f}, '
                      f'params={res["n_params"]} ({res["train_s"]:.1f}s)', flush=True)
            del corpus
            gc.collect()

    print('ALL EXTRA BASELINES COMPLETE!', flush=True)


if __name__ == '__main__':
    main()
