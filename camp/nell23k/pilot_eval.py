#!/usr/bin/env python3
"""VALID-only native4D M0/M1/M5 evaluation on 1 completed pilot seed.
M1 and M5 are train-only, generalized DCRCP16 calibrators.
No TEST data is opened. Enforces exact RAW MRR agreement at best checkpoint.
"""
import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from pilot_prepare import BACKBONE, HERE, EXPECTED, sha, must
from pilot_run import GPU, inspect_assets
import cardinality_calibration_general as formal
from typed_role_general import prepare_calibration
from evaluation_helpers import max_mass_error
from training_settings import MAIN_NAME


def metrics(ranks, n_entities):
    x = np.asarray(ranks, dtype=np.float64)
    must(len(x)>0 and np.isfinite(x).all(), 'INVALID_RANKS')
    must(bool((x>=1).all()) and bool((x<=n_entities).all()), 'RANK_OUT_OF_BOUNDS')
    return {
        'MRR': float(np.mean(1/x)), 'MR': float(np.mean(x)),
        'Hit@1': float(np.mean(x<=1)), 'Hit@3': float(np.mean(x<=3)),
        'Hit@10': float(np.mean(x<=10)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=list(EXPECTED), required=True)
    p.add_argument('--seed', type=int, default=57)
    p.add_argument('--batch-size', type=int, default=16)
    args = p.parse_args()
    name = args.dataset
    must(args.seed==57, 'SEED_LOCKED_57')
    must(os.environ.get('CUDA_VISIBLE_DEVICES')==GPU[name], 'WRONG_GPU_' + name)
    must(torch.cuda.is_available() and torch.cuda.device_count()==1, 'ONE_GPU_REQUIRED')
    must(1 <= args.batch_size <= 64, 'EVAL_BATCH_RANGE')
    inspect_assets(name)
    run = HERE / 'runs' / name / ('FORMAL_seed' + str(args.seed))
    meta = json.loads((run / 'COMPLETE_VALID.json').read_text())
    proto = json.loads((run / 'PROTOCOL.json').read_text())
    must(meta.get('status')=='PILOT_TRAIN_VALID_PASS' and meta.get('mode')=='formal', 'NOT_FORMAL_COMPLETE')
    must(meta['dataset']==name and meta['seed']==args.seed, 'META_DATASET_SEED_MISMATCH')
    must(meta['checkpoint_sha256']==sha(run/'best.pth'), 'CHECKPOINT_SHA_CHANGED')
    must(meta['source_model_sha256']==sha(BACKBONE/MAIN_NAME), 'SOURCE_SHA_CHANGED')
    must(proto['mode']=='formal' and proto['test_access']=='forbidden', 'PROTOCOL_CHANGED')
    report = run / 'VALID_M0_M1_M5.json'
    must(not report.exists(), 'EVAL_REPORT_ALREADY_EXISTS')

    sys.path.insert(0, str(BACKBONE))
    os.chdir(BACKBONE)
    spec = importlib.util.spec_from_file_location('native4d_general_valid', BACKBONE/MAIN_NAME)
    q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    print('CALIBRATION_TRAIN_ONLY_START', name, flush=True)
    env = prepare_calibration(q, name)
    buff = env['as_buffers'](torch.device('cuda:0'))
    role = torch.as_tensor(env['real_score'], dtype=torch.float32, device='cuda:0')
    results = {}
    invoked = [False]

    def capture(model, bert, train_loader, valid_loader, test_loader, cfg, device,
                tokenizer, groundtruth, ids, query2positives, complex_weight, qnc_loo):
        assert not invoked[0]
        invoked[0] = True
        must(test_loader is None, 'TEST_LOADER_NOT_NONE')
        must(cfg.smoke_batches==0, 'SMOKE_FLAG_IN_EVAL')
        must(len(valid_loader.dataset)==2*EXPECTED[name][1], 'VALID_QUERY_COUNT')
        state = torch.load(run/'best.pth', map_location='cpu', weights_only=True)
        must(tuple(state['relation_profiles'].shape)==(2*EXPECTED[name][3],4), 'NOT_NATIVE4D')
        must(set(state)==set(model.state_dict()), 'CHECKPOINT_KEYS_MISMATCH')
        model.load_state_dict(state, strict=True)
        model.eval()
        bert.eval()
        candid_scale = float(meta['best_cand_scale'])
        ranks = {'M0_RAW':[], 'M1_FP16':[], 'M5_FULL':[]}
        max_mass_err = 0.0
        with torch.inference_mode():
            for batch_no, (tok, h, r, t) in enumerate(valid_loader, 1):
                tok,h,r,t = [x.to(device) for x in (tok,h,r,t)]
                emb = q.v11.build_input_embeddings(bert,tok,device)
                raw, _, _ = model(emb,tok,h,r,t,
                                 camp_scale=cfg.eval_camp_scale,
                                 ctx_scale=cfg.eval_ctx_scale,
                                 cand_scale=candid_scale)
                fp, _ = formal.apply_16(raw,h,r,t,False,buff)
                full = env['cell_normalized'](fp,r,buff,role)
                max_mass_err = max(max_mass_err,max_mass_error(fp,full,r,buff['cell16'],16))
                must(max_mass_err < 3e-6, 'CELL_MASS_CONSERVATION')
                rh = q.v11.batch_r_h_from_input_ids(tok, tokenizer)
                for key, score in (('M0_RAW',raw),('M1_FP16',fp),('M5_FULL',full)):
                    must(bool(torch.isfinite(score).all()), 'NONFINITE_' + key)
                    ranked, _ = q.filtered_ranks_raw_logits(score,groundtruth,ids,rh,t,
                                                            modes='tail',return_ties=True)
                    ranks[key].extend(ranked.cpu().tolist())
                if batch_no%10==0:
                    print('PILOT_VALID_EVAL_PROGRESS',name,batch_no,'/',len(valid_loader),flush=True)
        must(all(len(x)==2*EXPECTED[name][1] for x in ranks.values()), 'EVAL_QUERY_COUNT')
        values = {key: metrics(x,len(ids)) for key,x in ranks.items()}
        raw = values['M0_RAW']['MRR']
        expected = float(meta['best_raw_valid_mrr'])
        must(abs(raw-expected)<=1e-4, f'RAW_REPLAY_MISMATCH_{raw:.8f}_vs_{expected:.8f}')
        results.update({
            'status':'PILOT_VALID_M0_M1_M5_PASS', 'dataset':name,
            'seed':args.seed, 'split':'VALID_ONLY_TRAIN_PLUS_VALID_FILTER',
            'queries':2*EXPECTED[name][1], 'entities':len(ids),
            'train_only_calibration':True, 'test_access':'forbidden',
            'best_epoch':meta['best_epoch'], 'checkpoint_sha256':meta['checkpoint_sha256'],
            'source_model_sha256':meta['source_model_sha256'],
            'max_16cell_mass_error':max_mass_err,
            'active_relations':int(env['active'].sum()),
            'supported_role_bins':int(env['supported_role_bins']),
            'M1_minus_RAW':values['M1_FP16']['MRR']-raw,
            'M5_minus_M1':values['M5_FULL']['MRR']-values['M1_FP16']['MRR'],
            'metrics':values,
        })
        del state
        gc.collect()

    flags = dict(proto['runner_flags'])
    flags.update({
        '--val_batch_size': str(args.batch_size),
        '--smoke_batches': '0',
        '--weight_path': str(run/'UNUSED_EVAL.pth'),
        '--record_file': str(run/'UNUSED_EVAL.jsonl'),
        '--train_result_json_path':'', '--valid_result_json_path':'',
        '--audit_init_path':'', '--audit_init_json':'',
        '--test_data_path':'/__PILOT_TEST_FORBIDDEN__/test.tsv',
        '--test_result_json_path':'',
    })
    sys.argv = [MAIN_NAME] + [part for k,v in flags.items() for part in (k,str(v))]
    q.train = capture
    q.main()
    must(invoked[0] and results.get('status')=='PILOT_VALID_M0_M1_M5_PASS', 'EVAL_INCOMPLETE')
    report.write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    print('PILOT_VALID_M0_M1_M5_PASS',name,
          json.dumps({k:v['MRR'] for k,v in results['metrics'].items()}),flush=True)


if __name__ == '__main__':
    main()
