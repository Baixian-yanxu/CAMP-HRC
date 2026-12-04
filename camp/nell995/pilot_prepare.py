#!/usr/bin/env python3
"""Offline, validation-only, fail-closed dataset/semantic-asset adapter for native4D.

Use existing public datasets supplied under ../CAMP_3DATASET_PILOT_20261115.
Never reads any test split. Never touches ongoing WN/FB experiment files.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
INPUT = PROJECT / 'CAMP_3DATASET_PILOT_20261115'
BACKBONE = HERE / 'backbone'
FOUNDATION = PROJECT / 'wn18rr' / 'backbone' / 'local_models' / 'bert-base-uncased'
EXPECTED = {
    'NELL995': (149678, 543, 74536, 200),
    'NELL23K': (25445, 4961, 22925, 200),
    'CoDExM': (185584, 10310, 17050, 51),
}
SPECIAL = ('[PAD]', '[CLS]', '[SEP]', '[MASK]', '[UNK]')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def must(condition, message):
    if not condition:
        raise RuntimeError('STOP_' + message)


def lines(path):
    must(path.is_file(), 'MISSING_' + path.name)
    return [x for x in path.read_text(encoding='utf-8').splitlines() if x]


def triples(path):
    ret = []
    for i, line in enumerate(lines(path), 1):
        parts = line.split('\t')
        must(len(parts) == 3, 'MALFORMED_TRIPLE_' + str(i) + '_' + path.name)
        ret.append(tuple(parts))
    return ret


def clean_name(value):
    value = re.sub(r'^(?:E::|R::|_R::|be_R::)', '', value)
    value = re.sub(r'([a-z])([A-Z])', r'\1 \2', value)
    value = re.sub(r'[_/:.,;()\-]+', ' ', value)
    return ' '.join(value.split())[:200] or 'unknown'


def metadata_labels(path):
    if not path.is_file():
        return {}
    obj = json.loads(path.read_text(encoding='utf-8'))
    must(isinstance(obj, dict), 'INVALID_METADATA_FORMAT')
    return obj


def to_label(record):
    if isinstance(record, str):
        return record
    if isinstance(record, (list, tuple)):
        for z in record:
            v = to_label(z)
            if v:
                return v
        return ''
    if isinstance(record, dict):
        for key in ('label', 'name', 'title', 'en', 'value', 'description'):
            if key in record:
                v = to_label(record[key])
                if v:
                    return v
    return ''


def lookup_name(token, mapping):
    raw = token.removeprefix('E::') if hasattr(str, 'removeprefix') else token[3:]
    for key in (raw, token, 'http://www.wikidata.org/entity/' + raw,
                'https://www.wikidata.org/entity/' + raw):
        if key in mapping:
            s = to_label(mapping[key])
            if s:
                return s
    return ''


def prepare_data(name):
    src = INPUT / name
    report_path = src / 'PREP_REPORT.json'
    must(report_path.is_file(), 'MISSING_SOURCE_REPORT_' + name)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    expected = EXPECTED[name]
    observed = (report.get('train_triples'), report.get('valid_triples'),
                report.get('entities_total_vocab'), report.get('relations_original'))
    must(observed == expected, 'SOURCE_COUNTS_' + name + '_' + str(observed))
    inp = src / 'data'
    original_train = triples(inp / 'train.tsv')
    original_valid = triples(inp / 'valid_filter.tsv')
    entities = lines(inp / 'entities.txt')
    must((len(original_train), len(original_valid), len(entities)) == expected[:3],
         'ACTUAL_SOURCE_COUNTS_' + name)
    must(len(set(entities)) == len(entities), 'DUPLICATE_ENTITY_' + name)
    must(len(set(original_train)) == len(original_train), 'DUPLICATE_TRAIN_' + name)
    must(not set(original_train).intersection(original_valid), 'TRAIN_VALID_OVERLAP_' + name)
    entityset = set(entities)
    must(all(x.startswith('E::') for x in entities), 'ENTITY_NAMESPACE_' + name)
    relations = sorted({r for _, r, _ in original_train})
    must(len(relations) == expected[3], 'RELATION_COUNT_' + name)
    must(all(r.startswith('R::') for r in relations), 'RELATION_NAMESPACE_' + name)
    rset = set(relations)
    must(all(h in entityset and t in entityset and r in rset
             for h, r, t in original_train + original_valid), 'CATALOG_COVERAGE_' + name)

    # Native4D core uses '_' + name[3:] to decode be_ inverse relation.
    # Correct encoding: _R::foo  <=>  be_R::foo .
    def convert(rows):
        return [(h, '_' + r, t) for h, r, t in rows]
    train, valid = convert(original_train), convert(original_valid)
    rel = ['_' + r for r in relations]
    reverse = ['be' + r for r in rel]
    assert all(('be' + a == b) and ('_' + b[3:] == a)
               for a, b in zip(rel, reverse))
    dest = BACKBONE / 'data' / name
    dest.mkdir(parents=True, exist_ok=True)
    output = {
        'train.tsv': ''.join('\t'.join(row) + '\n' for row in train),
        'valid_filter.tsv': ''.join('\t'.join(row) + '\n' for row in valid),
        'entities.txt': '\n'.join(entities) + '\n',
        'reverse_relations.txt': '\n'.join(rel + reverse) + '\n',
    }
    for filename, content in output.items():
        p = dest / filename
        data = content.encode('utf-8')
        if p.exists():
            must(p.read_bytes() == data, 'EXISTING_DIFFERENT_DATA_' + str(p))
        else:
            p.write_bytes(data)
    fingerprints = {fn: sha(dest / fn) for fn in output}
    must(len(train) == expected[0] and len(valid) == expected[1], 'OUTPUT_COUNT_' + name)
    print('DATA_FORMAT_PASS', name, len(entities), len(rel),
          'train', len(train), 'valid', len(valid), 'cold_valid_entities',
          len({x for h, r, t in valid for x in (h, t)} -
              {x for h, r, t in train for x in (h, t)}), flush=True)
    return entities, rel + reverse, fingerprints, src


def build_assets(name, entities, all_relations, fingerprints, src):
    try:
        from tokenizers import Tokenizer, models
        from transformers import BertModel, BertTokenizer, BertTokenizerFast
    except ImportError as exc:
        raise RuntimeError('STOP_MISSING_TRANSFORMERS_OR_TOKENIZERS') from exc
    must((FOUNDATION / 'config.json').is_file(), 'BERT_CONFIG_MISSING_' + str(FOUNDATION))
    if (FOUNDATION / 'vocab.txt').is_file():
        lexical_vocab = FOUNDATION
    else:
        # Reuse an already installed BERT vocabulary, but never download remotely.
        alt = PROJECT / 'wn18rr' / 'backbone' / 'model' / 'vocab.txt'
        must(alt.is_file(), 'BERT_VOCAB_TXT_MISSING_CHECK_LOCAL_FOUNDATION_ASSETS')
        lexical_vocab = alt.parent
    try:
        base_tok = BertTokenizerFast(vocab_file=str(lexical_vocab / 'vocab.txt'), do_lower_case=True)
    except Exception:
        base_tok = BertTokenizer(vocab_file=str(lexical_vocab / 'vocab.txt'), do_lower_case=True)
    unique = list(entities) + list(all_relations) + list(SPECIAL)
    must(len(set(unique)) == len(unique), 'VOCAB_COLLISION_' + name)
    vocab = {token: i for i, token in enumerate(unique)}
    word_tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token='[UNK]'))
    dest = BACKBONE / 'model' / name
    dest.mkdir(parents=True, exist_ok=True)
    tokenizer_path = dest / 'tokenizer.json'
    weights_path = dest / 'word_embeddings.pt'
    manifest_path = dest / 'SEMANTIC_ASSET_MANIFEST.json'
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding='utf-8'))
        must(man['data_sha256'] == fingerprints, 'STALE_SEMANTIC_ASSETS_' + name)
        must(man['vocab_size'] == len(vocab), 'STALE_VOCAB_' + name)
        must(tokenizer_path.is_file() and weights_path.is_file(), 'PARTIAL_ASSET_' + name)
        must(sha(tokenizer_path) == man['tokenizer_sha256'] and
             sha(weights_path) == man['weights_sha256'], 'SEMANTIC_ASSET_HASH_' + name)
        print('SEMANTIC_ASSETS_REUSED', name, 'vocab', len(vocab), flush=True)
        return
    must(not tokenizer_path.exists() and not weights_path.exists(), 'PARTIAL_EXISTING_ASSETS_' + name)
    assert not any('test' in key.lower() for key in fingerprints)

    metadata = metadata_labels(src / 'metadata' / 'entities_en.json') if name == 'CoDExM' else {}
    semantic_names = {}
    match_count = 0
    for token in entities:
        label = lookup_name(token, metadata) if name == 'CoDExM' else ''
        if label:
            match_count += 1
        semantic_names[token] = label or clean_name(token)

    if name == 'CoDExM':
        relations_meta = metadata_labels(
            src / 'metadata' / 'relations_en.json'
        )

        covered = 0

        for token in all_relations:
            relation_id = token.split('R::', 1)[1]

            label = to_label(
                relations_meta.get(relation_id, {})
            )

            if label:
                covered += 1

            prefix = (
                'inverse of '
                if token.startswith('be_R::')
                else ''
            )

            semantic_names[token] = (
                prefix + (label or clean_name(token))
            )

        must(
            covered == len(all_relations),
            'CODEXM_RELATION_LABEL_COVERAGE'
        )

        print(
            'CODEXM_RELATION_LABEL_COVERAGE',
            covered,
            '/',
            len(all_relations),
            flush=True
        )
    if name == 'CoDExM':
        match_ratio = match_count / len(entities)
        print('CODEXM_ENGLISH_LABEL_COVERAGE', round(match_ratio, 6), flush=True)
        # Do not silently use numeric Q IDs as semantic signals.
        must(match_ratio >= 0.9, 'CODEXM_LOW_METADATA_COVERAGE_CHECK_ENTITY_JSON_STRUCTURE')

    print('LOADING_FROZEN_BERT_LEXICAL_EMBEDDINGS', FOUNDATION, flush=True)
    base = BertModel.from_pretrained(str(FOUNDATION), local_files_only=True)
    with torch.no_grad():
        src_embed = base.embeddings.word_embeddings.weight.detach().float().cpu().clone()
    del base
    torch.manual_seed(20261115)
    matrix = torch.zeros(len(vocab), src_embed.shape[1], dtype=torch.float32)
    unk_id = base_tok.unk_token_id
    fallback = src_embed[unk_id].clone()
    for idx, item in enumerate(unique):
        if item in SPECIAL:
            ids = [base_tok.convert_tokens_to_ids(item)]
        elif item in semantic_names:
            ids = base_tok.encode(semantic_names[item], add_special_tokens=False)[:24]
        else:
            ids = base_tok.encode(clean_name(item), add_special_tokens=False)[:24]
        ids = [int(x) for x in ids if x is not None and 0 <= int(x) < len(src_embed)]
        if not ids:
            matrix[idx] = fallback
        else:
            matrix[idx] = src_embed[ids].mean(0)
        if idx and idx % 20000 == 0:
            print('LEXICAL_INIT_PROGRESS', name, idx, '/', len(unique), flush=True)
    must(torch.isfinite(matrix).all().item(), 'NONFINITE_SEMANTIC_EMBEDDINGS')
    word_tokenizer.save(str(tokenizer_path))
    torch.save(matrix, weights_path)
    result = {
        'status': 'SEMANTIC_ASSETS_READY', 'dataset': name,
        'foundation_path': str(FOUNDATION),
        'foundation_config_sha256': sha(FOUNDATION / 'config.json'),
        'foundation_vocab_sha256': sha(lexical_vocab / 'vocab.txt'),
        'vocab_size': len(unique), 'embedding_dim': int(matrix.shape[1]),
        'data_sha256': fingerprints,
        'tokenizer_sha256': sha(tokenizer_path),
        'weights_sha256': sha(weights_path),
        'codex_english_label_coverage': match_count / len(entities) if name == 'CoDExM' else None,
        'semantic_init': 'mean pretrained BERT token embeddings of available names/descriptions; NOT WN-specific embeddings',
    }
    manifest_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print('SEMANTIC_ASSETS_PASS', name, len(unique), 'x', matrix.shape[1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=list(EXPECTED) + ['all'], default='all')
    args = parser.parse_args()
    names = list(EXPECTED) if args.dataset == 'all' else [args.dataset]
    for name in names:
        entities, relations, fingerprints, src = prepare_data(name)
        build_assets(name, entities, relations, fingerprints, src)
    print('ALL_REQUESTED_PILOT_ASSETS_PASS', ','.join(names), flush=True)


if __name__ == '__main__':
    main()
