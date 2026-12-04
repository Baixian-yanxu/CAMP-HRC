#!/usr/bin/env python3
"""Single-seed native-4D FULL training on an independent pilot dataset.

Train with unchanged WN native-4D backbone (not WN15 runner). Only data paths,
semantic initialization assets, batch/epoch budget and output are adapted.
Never reads test; full model = CAMP + QNC + MP-uniform + candidate/hard-miss.
M1/M5 are separate train-only post-hoc calibrations, evaluated afterward.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

from training_settings import MAIN_NAME, get_flags
from pilot_prepare import HERE, BACKBONE, FOUNDATION, EXPECTED, sha, must

GPU = {'NELL995': '5', 'NELL23K': '6', 'CoDExM': '7'}
BUDGETS = {
    'NELL995': {'epochs': 50, 'batch': 256, 'eval_batch': 32},
    'NELL23K': {'epochs': 80, 'batch': 512, 'eval_batch': 64},
    'CoDExM': {'epochs': 50, 'batch': 256, 'eval_batch': 32},
}


def flags_for(name, seed, out, epochs, batch, val_batch, smoke):
    data = BACKBONE / 'data' / name
    assets = BACKBONE / 'model' / name
    flags = get_flags(seed, out)
    flags.update({
        '--seed': str(seed), '--epochs': str(epochs),
        '--train_batch_size': str(batch), '--val_batch_size': str(val_batch),
        '--smoke_batches': str(smoke),
        '--embedding_path': str(assets / 'word_embeddings.pt'),
        '--tokenizer_path': str(assets / 'tokenizer.json'),
        '--model_path': str(FOUNDATION),
        '--train_data_path': str(data / 'train.tsv'),
        '--valid_data_path': str(data / 'valid_filter.tsv'),
        '--entity_path': str(data / 'entities.txt'),
        '--relation2id': str(data / 'reverse_relations.txt'),
        '--test_data_path': '/__PILOT_TEST_FORBIDDEN__/test.tsv',
        '--test_result_json_path': '',
        '--base_weight_path': '', '--resume_path': '',
        '--freeze_base_epochs': '0',
        '--audit_init_path': '', '--audit_init_json': '',
        '--weight_path': str(out / 'best.pth'),
        '--record_file': str(out / 'record.jsonl'),
        '--train_result_json_path': str(out / 'train.jsonl'),
        '--valid_result_json_path': str(out / 'valid.jsonl'),
        '--device': 'cuda:0',
    })
    # This is a store_true flag; never pass it with a value.
    flags.pop('--use_test_as_valid', None)
    if smoke:
        # Smoke must exercise the LATE branches, not only early base training.
        for kind in ('camp', 'ctx', 'mp', 'cand', 'hard_miss'):
            flags['--' + kind + '_start_epoch'] = '0'
            flags['--' + kind + '_warmup_epochs'] = '0'
        flags['--late_decay_start_epoch'] = '40'
    return flags


def inspect_assets(name):
    data = BACKBONE / 'data' / name
    asset = BACKBONE / 'model' / name
    manifest = asset / 'SEMANTIC_ASSET_MANIFEST.json'
    must(manifest.is_file(), 'MISSING_SEMANTIC_ASSETS_' + name + '_RUN_PILOT_PREPARE_FIRST')
    man = json.loads(manifest.read_text(encoding='utf-8'))
    for filename, value in man['data_sha256'].items():
        must(sha(data / filename) == value, 'DATA_SHA_CHANGED_' + name + '_' + filename)
    must(sha(asset / 'tokenizer.json') == man['tokenizer_sha256'], 'TOKENIZER_SHA_CHANGED_' + name)
    must(sha(asset / 'word_embeddings.pt') == man['weights_sha256'], 'WEIGHTS_SHA_CHANGED_' + name)
    must((FOUNDATION / 'config.json').is_file(), 'MISSING_BERT_FOUNDATION')
    return man


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=list(EXPECTED), required=True)
    p.add_argument('--seed', type=int, default=57)
    p.add_argument('--mode', choices=('smoke', 'formal'), required=True)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--eval-batch-size', type=int, default=None)
    p.add_argument('--epochs', type=int, default=None)
    args = p.parse_args()
    name = args.dataset
    must(args.seed == 57, 'PILOT_SEED_LOCKED_57')
    must(os.environ.get('CUDA_VISIBLE_DEVICES') == GPU[name], 'WRONG_PHYSICAL_GPU_FOR_' + name)
    import torch
    must(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'CUDA_ONE_GPU_REQUIRED')
    man = inspect_assets(name)
    defaults = BUDGETS[name]
    batch = args.batch_size or defaults['batch']
    val_batch = args.eval_batch_size or defaults['eval_batch']
    epochs = (1 if args.mode == 'smoke' else args.epochs or defaults['epochs'])
    must(8 <= batch <= 512 and 1 <= val_batch <= 128, 'BATCH_RANGE')
    must(epochs >= 1 and epochs <= 120, 'EPOCH_RANGE')
    out = HERE / 'runs' / name / (args.mode.upper() + '_seed' + str(args.seed))
    must(not out.exists(), 'OUTPUT_EXISTS_' + str(out))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    flags = flags_for(name, args.seed, out, epochs, batch, val_batch,
                      3 if args.mode == 'smoke' else 0)
    proto = {
        'status': 'STARTED', 'dataset': name, 'seed': args.seed,
        'mode': args.mode, 'test_access': 'forbidden',
        'train_only_calibration': True, 'semantic_asset_manifest': man,
        'source_model_sha256': sha(BACKBONE / MAIN_NAME),
        'source_v11_sha256': sha(BACKBONE / 'WN18RRmain-F-RCP-GATE-MP-v11.py'),
        'runner_flags': flags,
        'note': 'Native4D full training; M1/M5 applied only in post-hoc VALID evaluation.'
    }
    (out / 'PROTOCOL.json').write_text(json.dumps(proto, indent=2, ensure_ascii=False))
    print('PILOT_TRAIN_START', name, args.mode, 'PHYSICAL_GPU', GPU[name],
          'BATCH', batch, 'EPOCHS', epochs, flush=True)
    sys.argv = [MAIN_NAME] + [part for k, v in flags.items() for part in (k, str(v))]
    sys.path.insert(0, str(BACKBONE))
    os.chdir(BACKBONE)
    runpy.run_path(str(BACKBONE / MAIN_NAME), run_name='__main__')

    vals = out / 'valid.jsonl'
    must(vals.is_file() and (out / 'best.pth').is_file(), 'MISSING_VALID_OR_BEST_CKPT')
    rows = [json.loads(x) for x in vals.read_text().splitlines() if x.strip()]
    must(len(rows) == epochs, 'VALID_EPOCH_COUNT')
    must([r['epoch'] for r in rows] == list(range(1, epochs + 1)), 'VALID_EPOCH_ORDER')
    best = max(enumerate(rows), key=lambda it: (it[1]['MRR'], -it[0]))[1]
    trains = [json.loads(x) for x in (out/'train.jsonl').read_text().splitlines() if x.strip()]
    must(len(trains) == epochs, 'TRAIN_EPOCH_COUNT')
    best_epoch = best['epoch']
    complete = {
        'status': 'PILOT_TRAIN_VALID_PASS', 'mode': args.mode,
        'dataset': name, 'seed': args.seed, 'epochs_complete': epochs,
        'best_epoch': best_epoch, 'best_raw_valid_mrr': best['MRR'],
        'best_cand_scale': trains[best_epoch - 1]['cand_scale'],
        'checkpoint_sha256': sha(out / 'best.pth'),
        'source_model_sha256': proto['source_model_sha256'],
        'test_access': 'forbidden',
    }
    (out / 'COMPLETE_VALID.json').write_text(json.dumps(complete, indent=2))
    print('PILOT_TRAIN_VALID_PASS', json.dumps(complete), flush=True)


if __name__ == '__main__':
    main()
