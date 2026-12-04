"""Frozen WN18RR 4D runtime flags. Report labels are never used as RNG seeds."""
import json
from pathlib import Path

MAIN_NAME = 'WN18RRmain-F-RCP-GATE-MP-v141.py'
PLAN = Path(__file__).with_name('TRAINING_CONFIG_MP_UNIFORM.json')

def get_flags(original_training_seed, output_dir):
    cfg = json.loads(PLAN.read_text(encoding='utf-8'))
    flags = dict(cfg['runner_args'])
    if flags['--lambda_mp_target'] != '0.015' or flags['--mp_target_mode'] != 'uniform':
        raise RuntimeError('STOP_MP_UNIFORM_PROTOCOL_CHANGED')
    flags['--lambda_mp_target'] = '0.015'
    flags['--mp_target_mode'] = 'current_label'
    d = Path(output_dir)
    flags.update({
        '--seed': str(int(original_training_seed)),
        '--epochs': '50',
        '--train_data_path': 'data/WN18RR/train.tsv',
        '--valid_data_path': 'data/WN18RR/valid_filter.tsv',
        '--label_smoothing': '0.9',
        '--device': 'cuda:0',
        '--smoke_batches': '0',
        '--base_weight_path': '',
        '--resume_path': '',
        '--freeze_base_epochs': '0',
        '--weight_path': str(d / 'best.pth'),
        '--record_file': str(d / 'record.jsonl'),
        '--train_result_json_path': str(d / 'train.jsonl'),
        '--valid_result_json_path': str(d / 'valid.jsonl'),
        '--test_result_json_path': '',
        '--audit_init_path': '',
        '--audit_init_json': '',
        '--test_data_path': '/__RCP_TEST_ACCESS_FORBIDDEN__/test.tsv',
    })
    return flags
