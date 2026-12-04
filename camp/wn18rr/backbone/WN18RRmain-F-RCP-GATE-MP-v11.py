# -*- coding: utf-8 -*-
"""
WN18RR CAMP-PEMLM v11

核心目标：
尽量保持 PEMLM-F 主干不被破坏，在其上做“小残差、慢启动、复杂关系定向”的 RCP + GATE + MP 增强。

v11 = 主推稳定版：
1) RCP relation cardinality profile 只从 train 构造，避免数据泄露；
2) GATE/Residual 分支 zero-init + camp_scale warmup，前期严格接近 PEMLM-F；
3) MP loss 延迟启动 + 小权重 + 只对多正样本/复杂关系更强；
4) 支持加载原 PEMLM-F checkpoint 做 warm-start：--base_weight_path xxx；
5) valid 选 best，最后 final test。
"""

import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from tqdm import tqdm
from transformers import BertModel

from Utils.Embedding_models import TransE
from Utils.evaluation import filtered_ranks_raw_logits
from Utils.head2tailDataset import get_data_from_rawdata_fusion, OnlyTailDataset_fusion
from Utils.utils import read_triplets_from_txt, read_entity, count_groundtruth


class Classifier(nn.Module):
    def __init__(self, hidden_size, num_label):
        super(Classifier, self).__init__()
        self.linear = nn.Linear(hidden_size, num_label)

    def forward(self, x):
        return self.linear(x)


class simpleMLP(nn.Module):
    def __init__(self, input_size, output_size):
        super(simpleMLP, self).__init__()
        self.fc = nn.Linear(input_size, output_size)

    def forward(self, x):
        return self.fc(x)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def add_reverse_triples(triples):
    return list(triples) + [(t, 'be' + r, h) for h, r, t in triples]


def ensure_parent_dir(path):
    if path is None or path == '':
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def append_jsonl(path, obj):
    ensure_parent_dir(path)
    with open(path, 'a', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)
        f.write('\n')


def build_relation_type_profile(train_triples, relation2id):
    """Train-only one-hot relation types: 1-1, 1-N, N-1, N-N."""
    rel_num = len(relation2id)
    head_to_tails = [defaultdict(set) for _ in range(rel_num)]
    tail_to_heads = [defaultdict(set) for _ in range(rel_num)]
    for h, r, t in train_triples:
        if r in relation2id:
            rid = relation2id[r]
            head_to_tails[rid][h].add(t)
            tail_to_heads[rid][t].add(h)

    types = np.zeros((rel_num, 4), dtype=np.float32)
    for rid, (h2t, t2h) in enumerate(zip(head_to_tails, tail_to_heads)):
        tph = np.array([len(v) for v in h2t.values()], dtype=np.float32).mean() if h2t else 0.
        hpt = np.array([len(v) for v in t2h.values()], dtype=np.float32).mean() if t2h else 0.
        type_id = int(tph >= 1.5) + 2 * int(hpt >= 1.5)
        types[rid, type_id] = 1.
    print("[Relation types] counts [1-1, 1-N, N-1, N-N]:", types.sum(axis=0).astype(int).tolist())
    return torch.tensor(types, dtype=torch.float32)


def build_relation_complex_weight(profile_tensor, mode='nontrivial'):
    if profile_tensor.ndim != 2 or profile_tensor.size(1) != 4:
        raise ValueError('Expected four relation-type columns')

    one_to_n = profile_tensor[:, 1]
    n_to_one = profile_tensor[:, 2]
    n_to_n = profile_tensor[:, 3]

    if mode == 'none':
        w = torch.zeros(profile_tensor.size(0), dtype=torch.float32)
    elif mode == 'tail':
        w = one_to_n + n_to_n
    elif mode == 'nontrivial':
        w = one_to_n + n_to_one + n_to_n
    elif mode == 'all':
        w = torch.ones(profile_tensor.size(0), dtype=torch.float32)
    else:
        raise ValueError(f'Unknown complex mode: {mode}')

    return w.clamp(0.0, 1.0).float()


def build_query2positives(train_triples, entity2id, relation2id):
    q2p = defaultdict(set)
    skipped = 0

    for h, r, t in train_triples:
        if h not in entity2id or t not in entity2id or r not in relation2id:
            skipped += 1
            continue
        q2p[(entity2id[h], relation2id[r])].add(entity2id[t])

    print(f'[MP] query2positives built: queries={len(q2p)}, skipped={skipped}')
    multi = sum(1 for v in q2p.values() if len(v) > 1)
    print(f'[MP] multi-positive queries={multi} / {len(q2p)}')

    return {k: sorted(v) for k, v in q2p.items()}


def weighted_multi_positive_softmax_loss(
    logits,
    heads,
    relations,
    labels,
    query2positives,
    relation_complex_weight,
    apply_mode='multi_or_complex',
    target_mode='uniform',
):
    if target_mode not in ('uniform', 'current_label'):
        raise ValueError(f'Invalid target_mode={target_mode}')
    bsz, num_entities = logits.size()
    device = logits.device
    pos_mask = torch.zeros_like(logits, dtype=torch.bool)
    pos_count_list = []

    h_list = heads.detach().cpu().tolist()
    r_list = relations.detach().cpu().tolist()
    y_list = labels.detach().cpu().tolist()

    for i, (h, r, y) in enumerate(zip(h_list, r_list, y_list)):
        pos = query2positives.get((h, r), None)
        if not pos:
            pos = [y]
        if y not in pos:
            pos = list(pos) + [y]
        pos_t = torch.tensor(pos, dtype=torch.long, device=device)
        pos_mask[i, pos_t] = True
        pos_count_list.append(len(pos))

    pos_count = torch.tensor(pos_count_list, dtype=torch.float32, device=device).clamp_min(1.0)
    log_probs = F.log_softmax(logits, dim=-1)
    per_sample = (
        -(log_probs * pos_mask.float()).sum(dim=-1) / pos_count
        if target_mode == 'uniform'
        else -log_probs.gather(1, labels.view(-1, 1)).squeeze(1)
    )

    multi_w = (pos_count > 1.0).float()
    complex_w = relation_complex_weight.to(device)[relations].float().clamp(0.0, 1.0)

    if apply_mode == 'all':
        sample_w = torch.ones_like(per_sample)
    elif apply_mode == 'multi':
        sample_w = multi_w
    elif apply_mode == 'complex':
        sample_w = complex_w
    elif apply_mode == 'multi_or_complex':
        sample_w = torch.maximum(multi_w, complex_w)
    elif apply_mode == 'multi_and_complex':
        sample_w = multi_w * complex_w
    else:
        raise ValueError(f'Unknown mp_apply_mode: {apply_mode}')

    denom = sample_w.sum().clamp_min(1.0)
    loss = (per_sample * sample_w).sum() / denom
    active_ratio = (sample_w > 0).float().mean().detach()
    mean_pos = pos_count.mean().detach()

    return loss, active_ratio, mean_pos


def scheduled_value(epoch_idx, target, start_epoch, warmup_epochs):
    e = epoch_idx + 1

    if target <= 0:
        return 0.0

    if e <= start_epoch:
        return 0.0

    if warmup_epochs <= 0:
        return float(target)

    progress = min(1.0, max(0.0, (e - start_epoch) / float(warmup_epochs)))
    return float(target) * progress


class PEMLM_F_CAMP(nn.Module):
    def __init__(
        self,
        bert,
        transE,
        tokenizer,
        classifier,
        negative_nums,
        hidden_size,
        embedding_size,
        relation_profiles,
        profile_hidden_size=128,
        residual_dropout=0.1,
        complex_mode='nontrivial',
        device='cuda',
    ):
        super(PEMLM_F_CAMP, self).__init__()

        self.bert = bert.to(device)
        self.tokenizer = tokenizer
        self.mask_id = tokenizer.token_to_id('[MASK]')
        self.transE = transE
        self.classifier = classifier
        self.simplemlp = simpleMLP(hidden_size + embedding_size, hidden_size)

        self.negative_nums = negative_nums
        self.hidden_size = hidden_size
        self.embedding_size = embedding_size
        self.complex_mode = complex_mode

        self.register_buffer('relation_profiles', relation_profiles.float())
        self.register_buffer('relation_complex_weight', build_relation_complex_weight(relation_profiles, complex_mode))

        profile_dim = relation_profiles.size(1)

        self.profile_encoder = nn.Sequential(
            nn.Linear(profile_dim, profile_hidden_size),
            nn.LayerNorm(profile_hidden_size),
            nn.GELU(),
            nn.Dropout(residual_dropout),
            nn.Linear(profile_hidden_size, profile_hidden_size),
            nn.GELU(),
        )

        self.profile_film = nn.Linear(profile_hidden_size, hidden_size * 4)
        nn.init.zeros_(self.profile_film.weight)
        nn.init.zeros_(self.profile_film.bias)

        cond_dim = hidden_size * 2 + embedding_size * 2 + profile_hidden_size

        self.head_delta_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(residual_dropout),
            nn.Linear(hidden_size, hidden_size),
        )

        self.relation_delta_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(residual_dropout),
            nn.Linear(hidden_size, hidden_size),
        )

        self.head_gate_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(residual_dropout),
            nn.Linear(hidden_size, hidden_size),
        )

        self.relation_gate_mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(residual_dropout),
            nn.Linear(hidden_size, hidden_size),
        )

        for block in [self.head_delta_mlp, self.relation_delta_mlp, self.head_gate_mlp, self.relation_gate_mlp]:
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)

        self.head_beta = nn.Parameter(torch.tensor(1.0))
        self.relation_beta = nn.Parameter(torch.tensor(1.0))

    def _camp_fusion(self, semantic_head, semantic_relation, head_struct, relation_struct, relations, camp_scale, rcp_query_features=None):
        base_head = self.simplemlp(torch.cat([semantic_head, head_struct], dim=-1))
        base_relation = self.simplemlp(torch.cat([semantic_relation, relation_struct], dim=-1))

        profile = self.relation_profiles[relations]
        profile_h = self.profile_encoder(profile)

        if rcp_query_features is not None:
            profile_h = profile_h + self.rcp_query_proj(rcp_query_features)

        film = self.profile_film(profile_h)
        h_scale, h_shift, r_scale, r_shift = torch.chunk(film, 4, dim=-1)

        rcp_head_struct = head_struct * (1.0 + h_scale) + h_shift
        rcp_relation_struct = relation_struct * (1.0 + r_scale) + r_shift

        cond = torch.cat([
            semantic_head,
            semantic_relation,
            rcp_head_struct,
            rcp_relation_struct,
            profile_h,
        ], dim=-1)

        head_delta = self.head_delta_mlp(cond)
        relation_delta = self.relation_delta_mlp(cond)

        head_gate = torch.sigmoid(self.head_gate_mlp(cond))
        relation_gate = torch.sigmoid(self.relation_gate_mlp(cond))

        rel_w = self.relation_complex_weight[relations].view(-1, 1).to(base_head.device)
        scale = float(camp_scale)

        head_residual = scale * rel_w * self.head_beta * head_gate * head_delta
        relation_residual = scale * rel_w * self.relation_beta * relation_gate * relation_delta

        final_head = base_head + head_residual
        final_relation = base_relation + relation_residual

        # Keep differentiable regularization separate from detached monitoring.
        gate_reg_loss = (0.5 * (head_gate.mean() + relation_gate.mean()) - 0.5).pow(2)
        with torch.no_grad():
            eps = 1e-12
            aux = {
                'gate_mean': 0.5 * (head_gate.mean() + relation_gate.mean()).detach(),
                'gate_std': 0.5 * (head_gate.std() + relation_gate.std()).detach(),
                'complex_mean': rel_w.mean().detach(),
                'head_shift_ratio': (head_residual.norm(dim=-1).mean() / (base_head.norm(dim=-1).mean() + eps)).detach(),
                'rel_shift_ratio': (relation_residual.norm(dim=-1).mean() / (base_relation.norm(dim=-1).mean() + eps)).detach(),
            }

        aux['gate_reg_loss'] = gate_reg_loss
        return final_head, final_relation, aux

    def forward(self, inputs_embeds, input_ids, heads, relations, tails, camp_scale=0.0):
        head_embeddings, relation_embeddings, _ = self.transE(heads, relations, tails)

        x = inputs_embeds.clone()

        semantic_head_embedding = x[:, 1, :].clone()
        semantic_relation_embedding = x[:, 2, :].clone()

        fusion_head_output, fusion_relation_output, aux = self._camp_fusion(
            semantic_head_embedding,
            semantic_relation_embedding,
            head_embeddings,
            relation_embeddings,
            relations,
            camp_scale,
        )

        x[:, 1, :] = fusion_head_output
        x[:, 2, :] = fusion_relation_output

        output = self.bert(inputs_embeds=x)
        last_hidden = output['last_hidden_state']

        mask_states = []
        for hidden_state, ids in zip(last_hidden, input_ids):
            pos = (ids == self.mask_id).nonzero(as_tuple=False).view(-1)
            if pos.numel() == 0:
                pos = torch.tensor([3], device=ids.device, dtype=torch.long)
            mask_states.append(hidden_state[pos[0]])

        mask_hidden_state = torch.stack(mask_states, dim=0)

        structure_loss = self.transE.InfoNCE_loss(heads, relations, tails, self.negative_nums)
        logits = self.classifier(mask_hidden_state)

        return logits, structure_loss, aux


def set_base_trainability(model, trainable: bool):
    base_prefixes = ['bert', 'transE', 'classifier', 'simplemlp']

    for name, p in model.named_parameters():
        if any(name.startswith(prefix + '.') for prefix in base_prefixes):
            p.requires_grad = trainable
        else:
            p.requires_grad = True


def build_optimizer(model, args):
    tran_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.startswith('transE.entity_embeddings') or name.startswith('transE.relation_embeddings'):
            tran_params.append(param)
        else:
            other_params.append(param)

    params = []

    if tran_params:
        params.append({'params': tran_params, 'lr': args.tran_lr})

    if other_params:
        params.append({'params': other_params, 'lr': args.lr})

    return torch.optim.Adam(params, lr=args.lr)


def build_input_embeddings(bert, input_ids, device):
    word_embeds = bert.embeddings.word_embeddings(input_ids)
    pos_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=device)
    pos_embeds = bert.embeddings.position_embeddings(pos_ids)

    return word_embeds + pos_embeds


def batch_r_h_from_input_ids(input_ids, tokenizer):
    r_h = []

    for input_id in input_ids:
        r_token = tokenizer.id_to_token(input_id[2].item())
        h_token = tokenizer.id_to_token(input_id[1].item())
        r_h.append((r_token, h_token))

    return r_h


def ranking_metrics(total_rank):
    total_rank = torch.tensor(total_rank, dtype=torch.float32)

    return {
        'MR': total_rank.mean().item(),
        'MRR': torch.mean(1.0 / total_rank).item(),
        'Hit@1': torch.mean((total_rank <= 1).float()).item(),
        'Hit@3': torch.mean((total_rank <= 3).float()).item(),
        'Hit@10': torch.mean((total_rank <= 10).float()).item(),
    }


@torch.no_grad()
def evaluate_split(model, bert, dataloader, criterion, args, device, tokenizer, groundtruth, entity2id, split_name='valid'):
    model.eval()

    total_rank = []
    total_loss = 0.0
    total_cls = 0.0
    total_struct = 0.0
    n_batch = 0
    raw_tie_queries = 0
    max_raw_tie = 0

    bar = tqdm(total=len(dataloader), desc=f'{split_name}', ncols=120)

    for batch in dataloader:
        input_ids, heads, relations, labels = batch

        input_ids = input_ids.to(device)
        heads = heads.to(device)
        relations = relations.to(device)
        labels = labels.to(device)

        input_embeddings = build_input_embeddings(bert, input_ids, device)

        logits, structure_loss, aux = model(
            input_embeddings,
            input_ids,
            heads,
            relations,
            labels,
            camp_scale=args.eval_camp_scale,
        )

        classify_loss = criterion(logits, labels)
        loss = classify_loss + args.alpha * structure_loss

        total_loss += loss.item()
        total_cls += classify_loss.item()
        total_struct += structure_loss.item()
        n_batch += 1

        r_h = batch_r_h_from_input_ids(input_ids, tokenizer)
        ranks, tie_counts = filtered_ranks_raw_logits(
            logits.detach(), groundtruth, entity2id, r_h, labels,
            modes='tail', return_ties=True)
        total_rank.extend(ranks.detach().cpu().tolist())
        raw_tie_queries += int((tie_counts > 1).sum().item())
        max_raw_tie = max(max_raw_tie, int(tie_counts.max().item()))

        bar.set_postfix(loss=f'{loss.item():.4f}')
        bar.update(1)

    bar.close()

    metrics = ranking_metrics(total_rank)
    metrics.update({
        'queries_with_raw_ties': raw_tie_queries,
        'max_raw_tie_size': max_raw_tie,
        'loss': total_loss / max(n_batch, 1),
        'cls_loss': total_cls / max(n_batch, 1),
        'struct_loss': total_struct / max(n_batch, 1),
    })

    return metrics


def train(
    model,
    bert,
    train_loader,
    valid_loader,
    test_loader,
    args,
    device,
    tokenizer,
    groundtruth,
    entity2id,
    query2positives,
    relation_complex_weight,
):
    criterion = CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_mrr = -1.0
    best_epoch = -1
    base_loaded = getattr(args, '_base_loaded', False)

    if args.freeze_base_epochs > 0 and base_loaded:
        set_base_trainability(model, False)
        print(f'[Freeze] base modules frozen for first {args.freeze_base_epochs} epochs because base checkpoint is loaded.')
    else:
        set_base_trainability(model, True)
        if args.freeze_base_epochs > 0 and not base_loaded:
            print('[Freeze] freeze_base_epochs ignored because no base checkpoint was loaded.')

    optimizer = build_optimizer(model, args)

    for epoch in range(args.epochs):
        if base_loaded and args.freeze_base_epochs > 0 and (epoch + 1) == args.freeze_base_epochs + 1:
            print('[Freeze] unfreezing base modules and rebuilding optimizer.')
            set_base_trainability(model, True)
            optimizer = build_optimizer(model, args)

        camp_scale = scheduled_value(epoch, args.camp_scale_target, args.camp_start_epoch, args.camp_warmup_epochs)
        mp_lambda = scheduled_value(epoch, args.lambda_mp_target, args.mp_start_epoch, args.mp_warmup_epochs)

        model.train()

        train_loss = 0.0
        train_cls = 0.0
        train_struct = 0.0
        train_mp = 0.0
        train_gate_reg = 0.0
        aux_acc = defaultdict(float)
        n_batch = 0

        bar = tqdm(total=len(train_loader), desc=f'Epoch {epoch + 1}/{args.epochs}', ncols=140)

        for batch in train_loader:
            input_ids, heads, relations, labels = batch

            input_ids = input_ids.to(device)
            heads = heads.to(device)
            relations = relations.to(device)
            labels = labels.to(device)

            input_embeddings = build_input_embeddings(bert, input_ids, device)

            logits, structure_loss, aux = model(
                input_embeddings,
                input_ids,
                heads,
                relations,
                labels,
                camp_scale=camp_scale,
            )

            classify_loss = criterion(logits, labels)

            if mp_lambda > 0:
                mp_loss, mp_active_ratio, mp_mean_pos = weighted_multi_positive_softmax_loss(
                    logits,
                    heads,
                    relations,
                    labels,
                    query2positives,
                    relation_complex_weight,
                    apply_mode=args.mp_apply_mode,
                )
            else:
                mp_loss = logits.new_tensor(0.0)
                mp_active_ratio = logits.new_tensor(0.0)
                mp_mean_pos = logits.new_tensor(1.0)

            gate_reg = aux['gate_reg_loss']

            loss = classify_loss + args.alpha * structure_loss + mp_lambda * mp_loss + args.gamma_gate * gate_reg

            optimizer.zero_grad()
            loss.backward()

            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

            optimizer.step()

            train_loss += loss.item()
            train_cls += classify_loss.item()
            train_struct += structure_loss.item()
            train_mp += mp_loss.item()
            train_gate_reg += gate_reg.item()

            aux_acc['gate_mean'] += float(aux['gate_mean'].item())
            aux_acc['gate_std'] += float(aux['gate_std'].item())
            aux_acc['complex_mean'] += float(aux['complex_mean'].item())
            aux_acc['head_shift_ratio'] += float(aux['head_shift_ratio'].item())
            aux_acc['rel_shift_ratio'] += float(aux['rel_shift_ratio'].item())
            aux_acc['mp_active_ratio'] += float(mp_active_ratio.item())
            aux_acc['mp_mean_pos'] += float(mp_mean_pos.item())

            n_batch += 1

            bar.set_postfix(
                loss=f'{loss.item():.4f}',
                ce=f'{classify_loss.item():.4f}',
                tr=f'{structure_loss.item():.4f}',
                mp=f'{mp_loss.item():.4f}',
                cs=f'{camp_scale:.4f}',
                lm=f'{mp_lambda:.4f}',
            )
            bar.update(1)

        bar.close()

        train_log = {
            'split': 'train',
            'epoch': epoch + 1,
            'loss': train_loss / max(n_batch, 1),
            'cls_loss': train_cls / max(n_batch, 1),
            'struct_loss': train_struct / max(n_batch, 1),
            'mp_loss': train_mp / max(n_batch, 1),
            'gate_reg': train_gate_reg / max(n_batch, 1),
            'camp_scale': camp_scale,
            'mp_lambda': mp_lambda,
            'gate_mean': aux_acc['gate_mean'] / max(n_batch, 1),
            'gate_std': aux_acc['gate_std'] / max(n_batch, 1),
            'complex_mean': aux_acc['complex_mean'] / max(n_batch, 1),
            'head_shift_ratio': aux_acc['head_shift_ratio'] / max(n_batch, 1),
            'rel_shift_ratio': aux_acc['rel_shift_ratio'] / max(n_batch, 1),
            'mp_active_ratio': aux_acc['mp_active_ratio'] / max(n_batch, 1),
            'mp_mean_pos': aux_acc['mp_mean_pos'] / max(n_batch, 1),
        }

        print('[TRAIN]', json.dumps(train_log, ensure_ascii=False))
        append_jsonl(args.record_file, train_log)

        if args.train_result_json_path:
            append_jsonl(args.train_result_json_path, train_log)

        valid_metrics = evaluate_split(
            model,
            bert,
            valid_loader,
            criterion,
            args,
            device,
            tokenizer,
            groundtruth,
            entity2id,
            split_name='valid',
        )

        valid_log = {'split': 'valid', 'epoch': epoch + 1, **valid_metrics}

        print('[VALID]', json.dumps(valid_log, ensure_ascii=False))
        append_jsonl(args.record_file, valid_log)

        if args.valid_result_json_path:
            append_jsonl(args.valid_result_json_path, valid_log)

        if valid_metrics['MRR'] > best_mrr:
            best_mrr = valid_metrics['MRR']
            best_epoch = epoch + 1
            ensure_parent_dir(args.weight_path)
            torch.save(model.state_dict(), args.weight_path)

            print(f'[SAVE] best model saved: epoch={best_epoch}, valid_MRR={best_mrr:.9f}, path={args.weight_path}')

    print('=' * 80)
    print(f'BEST VALID: epoch={best_epoch}, MRR={best_mrr:.9f}')
    print('=' * 80)

    if os.path.exists(args.weight_path):
        state = torch.load(args.weight_path, map_location=device)
        model.load_state_dict(state, strict=False)
        print(f'[LOAD BEST] {args.weight_path}')

    criterion = CrossEntropyLoss(label_smoothing=args.label_smoothing)

    test_metrics = evaluate_split(
        model,
        bert,
        test_loader,
        criterion,
        args,
        device,
        tokenizer,
        groundtruth,
        entity2id,
        split_name='test',
    )

    test_log = {'split': 'test', 'best_valid_epoch': best_epoch, **test_metrics}

    print('[FINAL TEST]', json.dumps(test_log, ensure_ascii=False))
    append_jsonl(args.record_file, test_log)

    if args.test_result_json_path:
        append_jsonl(args.test_result_json_path, test_log)


def build_parser():
    parser = argparse.ArgumentParser(description='WN18RR CAMP-PEMLM v11/v12/v13 core')

    parser.add_argument('--train_batch_size', type=int, default=256)
    parser.add_argument('--val_batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--tran_lr', type=float, default=1e-3)
    parser.add_argument('--epochs', type=int, default=50)

    parser.add_argument('--model_path', type=str, default='bert-base-uncased')
    parser.add_argument('--embedding_path', type=str, default='model/WN18RR_word_embeddings.pt')
    parser.add_argument('--embedding_size', type=int, default=768)
    parser.add_argument('--tokenizer_path', type=str, default='model/WN18RR_tokenizer.json')

    parser.add_argument('--relation2id', type=str, default='data/WN18RR/reverse_relations.txt')
    parser.add_argument('--entity_path', type=str, default='data/WN18RR/entities.txt')
    parser.add_argument('--train_data_path', type=str, default='data/WN18RR/train.tsv')
    parser.add_argument('--valid_data_path', type=str, default='data/WN18RR/valid_filter.tsv')
    parser.add_argument('--test_data_path', type=str, default='data/WN18RR/test_filter.tsv')

    parser.add_argument('--hidden_size', type=int, default=768)
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--alpha', type=float, default=2.0)
    parser.add_argument('--negative_nums', type=int, default=2048)
    parser.add_argument('--label_smoothing', type=float, default=0.8)
    parser.add_argument('--device', type=str, default='cuda')

    parser.add_argument('--weight_path', type=str, default='parameter/WN18RR_CAMP_v11_best.pth')
    parser.add_argument('--record_file', type=str, default='record/WN18RR_CAMP_v11_record.jsonl')

    parser.add_argument('--train_result_json_path', type=str, default='')
    parser.add_argument('--valid_result_json_path', type=str, default='')
    parser.add_argument('--test_result_json_path', type=str, default='')

    parser.add_argument('--base_weight_path', type=str, default='')
    parser.add_argument('--resume_path', type=str, default='')
    parser.add_argument('--freeze_base_epochs', type=int, default=0)

    parser.add_argument('--profile_hidden_size', type=int, default=128)
    parser.add_argument('--residual_dropout', type=float, default=0.1)
    parser.add_argument('--complex_mode', type=str, default='nontrivial', choices=['tail', 'nontrivial', 'all', 'none'])

    parser.add_argument('--camp_scale_target', type=float, default=0.05)
    parser.add_argument('--camp_start_epoch', type=int, default=5)
    parser.add_argument('--camp_warmup_epochs', type=int, default=15)
    parser.add_argument('--eval_camp_scale', type=float, default=0.05)

    parser.add_argument('--gamma_gate', type=float, default=1e-4)

    parser.add_argument('--lambda_mp_target', type=float, default=0.01)
    parser.add_argument('--mp_start_epoch', type=int, default=10)
    parser.add_argument('--mp_warmup_epochs', type=int, default=15)
    parser.add_argument('--mp_apply_mode', type=str, default='multi_or_complex',
                        choices=['all', 'multi', 'complex', 'multi_or_complex', 'multi_and_complex'])

    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--use_test_as_valid', action='store_true')

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')

    print('[Args]', json.dumps(vars(args), ensure_ascii=False, indent=2))
    print('[Device]', device)

    ensure_parent_dir(args.weight_path)
    ensure_parent_dir(args.record_file)

    train_data = read_triplets_from_txt(args.train_data_path)
    valid_data = read_triplets_from_txt(args.valid_data_path)
    test_data = read_triplets_from_txt(args.test_data_path)

    only_tail_train = add_reverse_triples(train_data)
    only_tail_valid = add_reverse_triples(valid_data)
    only_tail_test = add_reverse_triples(test_data)

    entity2id = read_entity(args.entity_path)
    relation2id = read_entity(args.relation2id)

    label_num = len(entity2id)
    relation_num = len(relation2id)

    print(f'[Data] train={len(only_tail_train)}, valid={len(only_tail_valid)}, test={len(only_tail_test)}')
    print(f'[Data] entities={label_num}, relations={relation_num}')

    groundtruth = count_groundtruth(only_tail_train, only_tail_valid, only_tail_test)

    relation_profiles = build_relation_type_profile(only_tail_train, relation2id)
    relation_complex_weight = build_relation_complex_weight(relation_profiles, args.complex_mode).to(device)
    query2positives = build_query2positives(only_tail_train, entity2id, relation2id)

    tokenizer = Tokenizer.from_file(args.tokenizer_path)

    bert = BertModel.from_pretrained(args.model_path).to(device)

    new_word_embeddings_weight = torch.load(args.embedding_path, map_location='cpu')
    bert.embeddings.word_embeddings.weight = torch.nn.Parameter(new_word_embeddings_weight.to(device))

    transe = TransE(label_num, relation_num, args.embedding_size, groundtruth, entity2id)
    classifier = Classifier(args.hidden_size, label_num)

    model = PEMLM_F_CAMP(
        bert=bert,
        transE=transe,
        tokenizer=tokenizer,
        classifier=classifier,
        negative_nums=args.negative_nums,
        hidden_size=args.hidden_size,
        embedding_size=args.embedding_size,
        relation_profiles=relation_profiles,
        profile_hidden_size=args.profile_hidden_size,
        residual_dropout=args.residual_dropout,
        complex_mode=args.complex_mode,
        device=device,
    ).to(device)

    args._base_loaded = False

    if args.base_weight_path and os.path.exists(args.base_weight_path):
        ckpt = torch.load(args.base_weight_path, map_location=device)
        missing, unexpected = model.load_state_dict(ckpt, strict=False)
        args._base_loaded = True
        print(f'[WarmStart] loaded PEMLM-F base checkpoint: {args.base_weight_path}')
        print(f'[WarmStart] missing={len(missing)}, unexpected={len(unexpected)}')
    elif args.base_weight_path:
        print(f'[WarmStart] base checkpoint not found: {args.base_weight_path}')

    if args.resume_path and os.path.exists(args.resume_path):
        ckpt = torch.load(args.resume_path, map_location='cpu', weights_only=True)
        from checkpoint import migrate_checkpoint
        missing, unexpected = model.load_state_dict(migrate_checkpoint(ckpt), strict=True)
        print(f'[Resume] loaded CAMP checkpoint: {args.resume_path}')
        print(f'[Resume] missing={len(missing)}, unexpected={len(unexpected)}')
    elif args.resume_path:
        print(f'[Resume] checkpoint not found: {args.resume_path}')

    train_input_ids, train_heads, train_relations, train_labels = get_data_from_rawdata_fusion(
        tokenizer,
        only_tail_train,
        entity2id,
        relation2id,
        'tail-batch',
    )

    valid_source = only_tail_test if args.use_test_as_valid else only_tail_valid

    valid_input_ids, valid_heads, valid_relations, valid_labels = get_data_from_rawdata_fusion(
        tokenizer,
        valid_source,
        entity2id,
        relation2id,
        'tail-batch',
    )

    test_input_ids, test_heads, test_relations, test_labels = get_data_from_rawdata_fusion(
        tokenizer,
        only_tail_test,
        entity2id,
        relation2id,
        'tail-batch',
    )

    train_dataset = OnlyTailDataset_fusion(train_input_ids, train_heads, train_relations, train_labels)
    valid_dataset = OnlyTailDataset_fusion(valid_input_ids, valid_heads, valid_relations, valid_labels)
    test_dataset = OnlyTailDataset_fusion(test_input_ids, test_heads, test_relations, test_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    train(
        model=model,
        bert=bert,
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        args=args,
        device=device,
        tokenizer=tokenizer,
        groundtruth=groundtruth,
        entity2id=entity2id,
        query2positives=query2positives,
        relation_complex_weight=relation_complex_weight,
    )


if __name__ == '__main__':
    main()
