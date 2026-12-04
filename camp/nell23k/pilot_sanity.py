#!/usr/bin/env python3
"""Fail-closed pre-launch integrity checks; no GPU or checkpoint writes."""
import ast
import hashlib
import json
from pathlib import Path

from pilot_prepare import HERE, BACKBONE, FOUNDATION, EXPECTED, prepare_data, sha, must
from pilot_run import inspect_assets

EXPECTED_SOURCE = {
    'WN18RRmain-F-RCP-GATE-MP-v11.py': '8c12b9acd210c353b5fbe7c14eac008478549e143b78f777240d5dc080328354',
    'WN18RRmain-F-RCP-GATE-MP-v141.py': 'd45a75380f6c75afc30ba691ce1b57c15107c1117a6b58b8872d4a23ef3a9d34',
}

def main():
    for filename, expected in EXPECTED_SOURCE.items():
        p = BACKBONE / filename
        must(sha(p)==expected, 'NATIVE4D_BACKBONE_SOURCE_CHANGED_' + filename)
        ast.parse(p.read_text(encoding='utf-8'))
        print('SOURCE_HASH_AND_SYNTAX_PASS', filename, flush=True)
    main_src = (BACKBONE/'WN18RRmain-F-RCP-GATE-MP-v141.py').read_text()
    # Hard-coded in full backbone; not merely a flag.
    must('test_data = []  # Validation-only pilot' in main_src,
         'BACKBONE_TEST_DISABLED_GUARD_NOT_PRESENT')
    must('only_tail_test = []' in main_src and 'test_loader = None' in main_src,
         'BACKBONE_NO_TEST_LOADER_GUARD_NOT_PRESENT')
    for name in EXPECTED:
        prepare_data(name)  # reads only source train+valid and freezes canonical copy
        inspect_assets(name)
        print('PILOT_DATA_SEMANTIC_ASSET_PASS', name, flush=True)
    print('PILOT_3DATASETS_PREFLIGHT_PASS', flush=True)


if __name__ == '__main__':
    main()
