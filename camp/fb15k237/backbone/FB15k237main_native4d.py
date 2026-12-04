# -*- coding: utf-8 -*-

# ============================================================
# CAMP-v87 generated from CAMP-v79.
# ONLY_COMPLEX
# Parent version: v55
# Warm-start checkpoint: parameter/WN18RR_PEMLM-F_BASE_paper50.pth
# ============================================================

# ================================================================
# CAMP-v55 generated directly from CAMP-v50.
# v50 + late hard-miss margin decay: margin ratio decays to 0.90.
# Base checkpoint:
#   --base_weight_path parameter/WN18RR_PEMLM-F_BASE_paper50.pth
# NOTE:
#   This file is a complete standalone training script.
#   It does NOT depend on the broken make_v54_to_v57_from_v50.py.
# ================================================================

"""
FB15k-237 native4D CAMP-PEMLM: unified with WN/CoDEx-S protocol

v42 = v26 + conservative candidate semantic residual + miss-only hard rank repair.

Keep v13 unchanged:
  - RCP residual schedule: camp_scale_target=0.08, start=5, warmup=12
  - MP loss: lambda_mp_target=0.015, start=10, warmup=12, multi_or_complex
  - complex_mode=nontrivial
  - PEMLM-F base warm-start supported via --base_weight_path

New in v26:
  - Build train-only entity_neighbor_ctx[h] from only-tail train triples.
  - Add a lightweight zero-init residual only to the head token:
        final_head = base_head + RCP_residual + ctx_scale * rel_w * ctx_gate * ctx_delta
  - Relation token residual is not changed, to keep attribution clean.
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from tqdm import tqdm
from transformers import BertModel

from Utils.Embedding_models import TransE
from Utils.complex_variants import ComplExN3
from Utils.evaluation import filtered_ranks_raw_logits
from Utils.head2tailDataset import get_data_from_rawdata_fusion, OnlyTailDataset_fusion
from Utils.utils import read_triplets_from_txt, read_entity, count_groundtruth


def _load_v11_module():
    here = Path(__file__).resolve().parent
    v11_path = here / 'FB15k237core_native4d.py'
    if not v11_path.exists():
        raise FileNotFoundError(f'Cannot find v11 core file: {v11_path}')
    spec = importlib.util.spec_from_file_location('camp_v11_core_for_v26', str(v11_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v11 = _load_v11_module()


def _has_flag(flag):
    return any(arg == flag or arg.startswith(flag + '=') for arg in sys.argv[1:])


def _inject_defaults(defaults):
    injected = [sys.argv[0]]
    for flag, value in defaults:
        if not _has_flag(flag):
            injected.extend([flag, str(value)])
    injected.extend(sys.argv[1:])
    sys.argv = injected


def build_id2name(name2id):
    id2name = [None] * len(name2id)
    for k, v in name2id.items():
        id2name[v] = k
    return id2name


def safe_token_embedding(tokenizer, embedding_weight, token, hidden_size):
    tid = tokenizer.token_to_id(token)
    if tid is None or tid < 0 or tid >= embedding_weight.size(0):
        return torch.zeros(hidden_size, dtype=torch.float32)
    return embedding_weight[tid].detach().float().cpu()




def build_relation_tail_prior(train_triples, entity2id, relation2id):
    rel_num = len(relation2id)
    ent_num = len(entity2id)
    prior = torch.zeros(rel_num, ent_num, dtype=torch.float32)

    skipped = 0
    for h, r, t in train_triples:
        if r not in relation2id or t not in entity2id:
            skipped += 1
            continue
        prior[relation2id[r], entity2id[t]] += 1.0

    prior = torch.log1p(prior)
    nonzero_rel = 0
    for rid in range(rel_num):
        row = prior[rid]
        nz = row > 0
        if nz.any():
            nonzero_rel += 1
            vals = row[nz]
            row[nz] = (vals - vals.mean()) / (vals.std().clamp_min(1e-6) if vals.numel() > 1 else vals.new_tensor(1.0))
            row[nz] = torch.tanh(row[nz])
            prior[rid] = row

    if not bool(torch.isfinite(prior).all()):
        raise RuntimeError("STOP_NONFINITE_RELATION_TAIL_PRIOR")
    print(f"[REL_PRIOR] shape={tuple(prior.shape)}, nonzero_rel={nonzero_rel}/{rel_num}, skipped={skipped}")
    return prior


def relation_bin_valid_calibrate_logits(logits, relations, relation_profiles, relation_tail_prior, scale=0.0015, n_to_one_discount=0.50):
    if float(scale) <= 0.0:
        return logits
    if relation_profiles is None:
        return logits
    if relation_profiles.ndim != 2 or relation_profiles.size(1) != 4:
        raise ValueError('Expected four relation-type columns')

    prof = relation_profiles[relations]
    one_to_n = prof[:, 1].float()
    n_to_one = prof[:, 2].float()
    n_to_n = prof[:, 3].float()

    gate = (one_to_n + n_to_n - float(n_to_one_discount) * n_to_one).clamp(0.0, 1.0).view(-1, 1)
    prior = relation_tail_prior.to(logits.device)[relations]
    return logits + float(scale) * gate * prior


def build_entity_semantic_matrix(entity2id, tokenizer, word_embedding_weight, hidden_size=768):
    """Build a normalized pre-encoded entity semantic matrix for candidate-side residual."""
    id2entity = build_id2name(entity2id)
    entity_sem = torch.zeros(len(entity2id), hidden_size, dtype=torch.float32)
    for eid, name in enumerate(id2entity):
        if name is not None:
            entity_sem[eid] = safe_token_embedding(tokenizer, word_embedding_weight, name, hidden_size)

    nonzero = entity_sem.abs().sum(dim=-1) > 0
    if nonzero.any():
        dense = entity_sem[nonzero]
        mean = dense.mean(dim=0, keepdim=True)
        std = dense.std(dim=0, keepdim=True).clamp_min(1e-6)
        entity_sem[nonzero] = (dense - mean) / std
    print(f'[CAND] built entity_semantic_matrix: shape={tuple(entity_sem.shape)}, observed={int(nonzero.sum().item())}/{len(entity2id)}')
    return entity_sem

from qnc_leave_one_out_v1 import LeaveOneOutQNC


def build_entity_neighbor_context(
    train_triples,
    entity2id,
    relation2id,
    tokenizer,
    word_embedding_weight,
    hidden_size=768,
    include_relation_hist=True,
):
    """
    Train-only query-aware neighbor context.

    Input triples should be only_tail_train, i.e. original + reverse triples. Therefore
    an entity's outgoing context already contains both original outgoing and reverse-direction
    incoming evidence through be* relations.

    Context vector per entity:
      [mean_neighbor_entity_semantic ; mean_neighbor_relation_semantic ; normalized_relation_hist]
    """
    num_entities = len(entity2id)
    num_relations = len(relation2id)
    hist_dim = num_relations if include_relation_hist else 0
    ctx_dim = hidden_size * 2 + hist_dim

    ctx = torch.zeros(num_entities, ctx_dim, dtype=torch.float32)
    count = torch.zeros(num_entities, dtype=torch.float32)

    id2entity = build_id2name(entity2id)
    id2relation = build_id2name(relation2id)

    entity_sem = torch.zeros(num_entities, hidden_size, dtype=torch.float32)
    for eid, name in enumerate(id2entity):
        if name is not None:
            entity_sem[eid] = safe_token_embedding(tokenizer, word_embedding_weight, name, hidden_size)

    relation_sem = torch.zeros(num_relations, hidden_size, dtype=torch.float32)
    for rid, name in enumerate(id2relation):
        if name is not None:
            relation_sem[rid] = safe_token_embedding(tokenizer, word_embedding_weight, name, hidden_size)

    skipped = 0
    for h, r, t in train_triples:
        if h not in entity2id or t not in entity2id or r not in relation2id:
            skipped += 1
            continue
        hid = entity2id[h]
        tid = entity2id[t]
        rid = relation2id[r]

        ctx[hid, :hidden_size] += entity_sem[tid]
        ctx[hid, hidden_size:hidden_size * 2] += relation_sem[rid]
        if include_relation_hist:
            ctx[hid, hidden_size * 2 + rid] += 1.0
        count[hid] += 1.0

    nonzero = count > 0
    if nonzero.any():
        ctx[nonzero, :hidden_size] = ctx[nonzero, :hidden_size] / count[nonzero].unsqueeze(1)
        ctx[nonzero, hidden_size:hidden_size * 2] = ctx[nonzero, hidden_size:hidden_size * 2] / count[nonzero].unsqueeze(1)
        if include_relation_hist:
            hist = ctx[nonzero, hidden_size * 2:]
            hist = hist / hist.sum(dim=1, keepdim=True).clamp_min(1.0)
            ctx[nonzero, hidden_size * 2:] = hist

    # Normalize dense semantic blocks feature-wise over observed entities only. This makes the
    # MLP scale safer while zero-degree entities remain exactly zero.
    if nonzero.any():
        dense = ctx[nonzero, :hidden_size * 2]
        mean = dense.mean(dim=0, keepdim=True)
        std = dense.std(dim=0, keepdim=True).clamp_min(1e-6)
        ctx[nonzero, :hidden_size * 2] = (dense - mean) / std

    print(f'[QNC] built entity_neighbor_ctx: shape={tuple(ctx.shape)}, observed_entities={int(nonzero.sum().item())}/{num_entities}, skipped={skipped}')
    return ctx


class PEMLM_F_CAMP_QNC(v11.PEMLM_F_CAMP):
    def __init__(
        self,
        *args,
        entity_neighbor_ctx,
        ctx_hidden_dim=128,
        ctx_dropout=0.05,
        ctx_apply_mode='nontrivial',
        cand_entity_sem=None,
        cand_dim=128,
        cand_dropout=0.05,
        cand_apply_mode='tail',
        cand_temperature=2.0,
        relation_tail_prior=None,
        reltype_1to1_scale=1.00,
        reltype_1ton_scale=1.06,
        reltype_nto1_scale=1.00,
        reltype_nton_scale=1.06,
        rcp_query2positives=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.register_buffer('entity_neighbor_ctx', entity_neighbor_ctx.float())
        self.ctx_apply_mode = ctx_apply_mode
        self.register_buffer('ctx_complex_weight', v11.build_relation_complex_weight(self.relation_profiles, ctx_apply_mode))

        ctx_input_dim = entity_neighbor_ctx.size(1)
        ctx_cond_dim = self.hidden_size * 2 + self.profile_encoder[-1].out_features if hasattr(self.profile_encoder[-1], 'out_features') else None
        # profile_encoder ends with GELU, so use explicit profile_hidden inferred from first Linear output.
        profile_hidden_dim = self.profile_encoder[0].out_features
        ctx_cond_dim = self.hidden_size * 2 + profile_hidden_dim + ctx_hidden_dim

        self.ctx_encoder = nn.Sequential(
            nn.Linear(ctx_input_dim, ctx_hidden_dim),
            nn.LayerNorm(ctx_hidden_dim),
            nn.GELU(),
            nn.Dropout(ctx_dropout),
            nn.Linear(ctx_hidden_dim, ctx_hidden_dim),
            nn.GELU(),
        )

        self.ctx_gate_mlp = nn.Sequential(
            nn.Linear(ctx_cond_dim, self.hidden_size),
            nn.GELU(),
            nn.Dropout(ctx_dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.ctx_delta_mlp = nn.Sequential(
            nn.Linear(ctx_cond_dim, self.hidden_size),
            nn.GELU(),
            nn.Dropout(ctx_dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
        )

        # Zero-init keeps the v13 warm-start behavior: at ctx_scale=0 or at init, QNC cannot
        # perturb PEMLM-F/CAMP rankings.
        nn.init.zeros_(self.ctx_gate_mlp[-1].weight)
        nn.init.zeros_(self.ctx_gate_mlp[-1].bias)
        nn.init.zeros_(self.ctx_delta_mlp[-1].weight)
        nn.init.zeros_(self.ctx_delta_mlp[-1].bias)
        self.ctx_beta = nn.Parameter(torch.tensor(1.0))

        if cand_entity_sem is None:
            cand_entity_sem = torch.zeros(self.entity_neighbor_ctx.size(0), self.hidden_size, dtype=torch.float32)
        self.register_buffer('cand_entity_sem', cand_entity_sem.float())
        if relation_tail_prior is None:
            relation_tail_prior = torch.zeros(self.relation_profiles.size(0), self.cand_entity_sem.size(0), dtype=torch.float32)
        self.register_buffer('relation_tail_prior', relation_tail_prior.float())
        self.cand_apply_mode = cand_apply_mode
        self.register_buffer('cand_complex_weight', v11.build_relation_complex_weight(self.relation_profiles, cand_apply_mode))
        self.cand_query_proj = nn.Sequential(
            nn.Dropout(cand_dropout),
            nn.Linear(self.hidden_size, cand_dim),
            nn.LayerNorm(cand_dim),
        )
        self.cand_entity_proj = nn.Sequential(
            nn.Linear(self.hidden_size, cand_dim),
            nn.LayerNorm(cand_dim),
        )
        self.cand_temperature = float(cand_temperature)
        self.cand_beta = nn.Parameter(torch.tensor(1.0))
        self.pos_query = nn.Parameter(torch.randn(1, 1, 768) * 0.02)
        self.pos_proj = nn.Linear(768, 768)

        # v79: relation-cardinality micro scale for candidate residual only.
        # Deliberately close to 1.0 to preserve v62's ranking boundary.
        self.reltype_1to1_scale = float(reltype_1to1_scale)
        self.reltype_1ton_scale = float(reltype_1ton_scale)
        self.reltype_nto1_scale = float(reltype_nto1_scale)
        self.reltype_nton_scale = float(reltype_nton_scale)
        self._init_rcp_cardinality_stats(rcp_query2positives)


    def _init_rcp_cardinality_stats(self, query2positives):
        import math as _math

        if not query2positives:
            raise RuntimeError("RCP_TRAIN_QUERY_MAP_MISSING")

        n_entities = self.cand_entity_sem.size(0)
        n_relations = self.relation_profiles.size(0)

        counts = torch.zeros(
            n_entities, n_relations,
            dtype=torch.float32
        )

        for (h, r), positives in query2positives.items():
            if not (
                0 <= int(h) < n_entities
                and 0 <= int(r) < n_relations
            ):
                raise RuntimeError("RCP_QUERY_ID_OUT_OF_RANGE")
            counts[int(h), int(r)] = len(positives)

        head_counts = counts.sum(dim=1)

        sums = torch.zeros(n_relations, 2)
        sums_sq = torch.zeros(n_relations, 2)
        weights = torch.zeros(n_relations)

        # Sample-weighted train LOO statistics.
        # Every directed training target excludes itself.
        for (h, r), positives in query2positives.items():
            d = len(positives)
            other = max(
                float(head_counts[int(h)].item()) - d,
                0.0
            )

            x = torch.tensor([
                _math.log1p(max(d - 1, 0)),
                _math.log1p(other)
            ], dtype=torch.float32)

            weights[int(r)] += d
            sums[int(r)] += d * x
            sums_sq[int(r)] += d * x.square()

        means = sums / weights.clamp_min(1).unsqueeze(1)
        variances = (
            sums_sq / weights.clamp_min(1).unsqueeze(1)
            - means.square()
        ).clamp_min(0)
        stds = torch.sqrt(variances)

        self.register_buffer(
            "rcp_train_query_counts",
            counts,
            persistent=False
        )
        self.register_buffer(
            "rcp_train_head_counts",
            head_counts,
            persistent=False
        )
        self.register_buffer(
            "rcp_local_means",
            means,
            persistent=False
        )
        self.register_buffer(
            "rcp_local_stds",
            stds,
            persistent=False
        )

        # Created after all existing modules, preserving
        # the RNG initialization order of original CAMP.
        profile_dim = self.profile_encoder[0].out_features
        self.rcp_query_proj = nn.Linear(
            4, profile_dim, bias=False
        )
        nn.init.zeros_(self.rcp_query_proj.weight)

        self.rcp_condition_mode = "query"

        print(
            "[RCP_CARD] MODE",
            self.rcp_condition_mode,
            "NEW_PARAMETERS",
            self.rcp_query_proj.weight.numel(),
            flush=True
        )

    def _rcp_query_features(self, heads, relations):
        qcount = self.rcp_train_query_counts[
            heads, relations
        ]
        hcount = self.rcp_train_head_counts[heads]

        # Training: target excluded.
        # Evaluation: only the complete training graph
        # is available, with no validation target lookup.
        observed_same = (
            qcount - (1.0 if self.training else 0.0)
        ).clamp_min(0.0)
        observed_other = (
            hcount - qcount
        ).clamp_min(0.0)

        observed = torch.stack([
            torch.log1p(observed_same),
            torch.log1p(observed_other)
        ], dim=-1)

        relation_mean = self.rcp_local_means[relations]
        relation_std = self.rcp_local_stds[relations]

        surprise = (
            (observed - relation_mean)
            / (relation_std + 0.5)
        ).clamp(-3.0, 3.0)

        if self.rcp_condition_mode == "relation":
            # Four active relation-conditioned inputs:
            # two means and two standard deviations.
            condition = relation_std
        elif self.rcp_condition_mode == "query":
            # Same adapter size, but query-specific deviations.
            condition = surprise
        else:
            raise RuntimeError("INVALID_RCP_CONDITION_MODE")

        features = torch.cat([
            relation_mean,
            condition
        ], dim=-1)

        if not torch.isfinite(features).all():
            raise RuntimeError("NONFINITE_RCP_CONDITION")

        return features

    def _camp_qnc_fusion(self, semantic_head, semantic_relation, head_struct, relation_struct, heads, relations, camp_scale, ctx_scale, qnc_override=None):
        base_head, base_relation, aux = self._camp_fusion(
            semantic_head,
            semantic_relation,
            head_struct,
            relation_struct,
            relations,
            camp_scale,
            rcp_query_features=self._rcp_query_features(
                heads, relations
            ),
        )

        profile = self.relation_profiles[relations]
        profile_h = self.profile_encoder(profile)
        if self.training and qnc_override is None:
            raise RuntimeError("F1 training requires target-excluded QNC")

        if qnc_override is None:
            ctx_raw = self.entity_neighbor_ctx[heads]
        else:
            expected_shape = (
                heads.numel(), self.entity_neighbor_ctx.size(1)
            )
            if tuple(qnc_override.shape) != expected_shape:
                raise RuntimeError("Invalid F1 QNC override shape")
            ctx_raw = qnc_override.to(
                device=self.entity_neighbor_ctx.device,
                dtype=self.entity_neighbor_ctx.dtype
            )
            if not torch.isfinite(ctx_raw).all():
                raise RuntimeError("Non-finite F1 QNC input")

        ctx_h = self.ctx_encoder(ctx_raw)

        ctx_cond = torch.cat([semantic_head, semantic_relation, profile_h, ctx_h], dim=-1)
        ctx_gate = torch.sigmoid(self.ctx_gate_mlp(ctx_cond))
        ctx_delta = self.ctx_delta_mlp(ctx_cond)

        rel_w = self.ctx_complex_weight[relations].view(-1, 1).to(base_head.device)
        ctx_residual = float(ctx_scale) * rel_w * self.ctx_beta * ctx_gate * ctx_delta
        final_head = base_head + ctx_residual

        with torch.no_grad():
            eps = 1e-12
            aux = dict(aux)
            aux['ctx_gate_mean'] = ctx_gate.mean().detach()
            aux['ctx_gate_std'] = ctx_gate.std().detach()
            aux['ctx_complex_mean'] = rel_w.mean().detach()
            aux['ctx_shift_ratio'] = (ctx_residual.norm(dim=-1).mean() / (base_head.norm(dim=-1).mean() + eps)).detach()
            aux['ctx_nonzero_ratio'] = (ctx_raw.abs().sum(dim=-1) > 0).float().mean().detach()

        return final_head, base_relation, aux

    def forward(self, inputs_embeds, input_ids, heads, relations, tails, camp_scale=0.0, ctx_scale=0.0, cand_scale=0.0, qnc_override=None):
        head_embeddings, relation_embeddings, _ = self.transE(heads, relations, tails)

        x = inputs_embeds.clone()
        semantic_head_embedding = x[:, 1, :].clone()
        semantic_relation_embedding = x[:, 2, :].clone()

        fusion_head_output, fusion_relation_output, aux = self._camp_qnc_fusion(
            semantic_head_embedding,
            semantic_relation_embedding,
            head_embeddings,
            relation_embeddings,
            heads,
            relations,
            camp_scale,
            ctx_scale,
            qnc_override=qnc_override,
        )

        x[:, 1, :] = fusion_head_output
        x[:, 2, :] = fusion_relation_output

        output = self.bert(inputs_embeds=x)
        last_hidden = output['last_hidden_state']

        _tri = []
        for hidden_state, ids in zip(last_hidden, input_ids):
            mpos = (ids == self.mask_id).nonzero(as_tuple=False).view(-1)
            if mpos.numel() == 0:
                mpos = torch.tensor([3], device=ids.device, dtype=torch.long)
            idx = torch.tensor([1, 2, mpos[0].item()], device=ids.device)
            _tri.append(hidden_state[idx])
        _tri = torch.stack(_tri, dim=0)
        _q = self.pos_query.expand(_tri.size(0), -1, -1)
        _a = torch.matmul(_q, _tri.transpose(1, 2)) / (768 ** 0.5)
        _a = torch.softmax(_a, dim=-1)
        mask_hidden_state = self.pos_proj(torch.matmul(_a, _tri).squeeze(1))

        structure_loss = self.transE.InfoNCE_loss(heads, relations, tails, self.negative_nums)
        logits = self.classifier(mask_hidden_state)
        if float(cand_scale) > 0.0:
            q_cand = self.cand_query_proj(mask_hidden_state)
            e_cand = self.cand_entity_proj(self.cand_entity_sem.to(mask_hidden_state.device))
            q_cand = F.normalize(q_cand, dim=-1)
            e_cand = F.normalize(e_cand, dim=-1)
            cand_score = torch.matmul(q_cand, e_cand.t())
            cand_score = cand_score - cand_score.mean(dim=-1, keepdim=True)
            cand_score = cand_score / cand_score.std(dim=-1, keepdim=True).clamp_min(1e-6)
            cand_score = torch.tanh(cand_score / max(self.cand_temperature, 1e-6))
            cand_rel_w = self.cand_complex_weight[relations].view(-1, 1).to(logits.device)

            # v79: tiny relation-type scale, derived from relation cardinality profile.
            prof = self.relation_profiles[relations]
            one_to_n = prof[:, 1].float().view(-1, 1)
            n_to_one = prof[:, 2].float().view(-1, 1)
            n_to_n = prof[:, 3].float().view(-1, 1)
            one_to_one = 1.0 - torch.clamp(one_to_n + n_to_one + n_to_n, 0.0, 1.0)

            reltype_scale = (
                one_to_one * self.reltype_1to1_scale
                + one_to_n * self.reltype_1ton_scale
                + n_to_one * self.reltype_nto1_scale
                + n_to_n * self.reltype_nton_scale
            ).clamp(0.80, 1.20).to(logits.device)

            cand_residual = float(cand_scale) * self.cand_beta * cand_rel_w * reltype_scale * cand_score
            logits = logits + cand_residual
            with torch.no_grad():
                aux = dict(aux)
                aux['cand_gate_mean'] = (cand_rel_w * reltype_scale).mean().detach()
                aux['cand_reltype_scale_mean'] = reltype_scale.mean().detach()
                aux['cand_score_std'] = cand_score.std(dim=-1).mean().detach()
                aux['cand_shift_std'] = cand_residual.std(dim=-1).mean().detach()
        else:
            with torch.no_grad():
                aux = dict(aux)
                aux['cand_gate_mean'] = logits.new_tensor(0.0).detach()
                aux['cand_reltype_scale_mean'] = logits.new_tensor(0.0).detach()
                aux['cand_score_std'] = logits.new_tensor(0.0).detach()
                aux['cand_shift_std'] = logits.new_tensor(0.0).detach()
        return logits, structure_loss, aux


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
    for idx, batch in enumerate(dataloader):
        if args.smoke_batches and idx >= args.smoke_batches: break
        input_ids, heads, relations, labels = batch
        input_ids = input_ids.to(device)
        heads = heads.to(device)
        relations = relations.to(device)
        labels = labels.to(device)

        input_embeddings = v11.build_input_embeddings(bert, input_ids, device)
        logits, structure_loss, aux = model(
            input_embeddings,
            input_ids,
            heads,
            relations,
            labels,
            camp_scale=args.eval_camp_scale,
            ctx_scale=args.eval_ctx_scale,
            cand_scale=getattr(args, '_runtime_eval_cand_scale', args.eval_cand_scale),
        )

        classify_loss = criterion(logits, labels)
        loss = classify_loss + args.alpha * structure_loss
        total_loss += loss.item()
        total_cls += classify_loss.item()
        total_struct += structure_loss.item()
        n_batch += 1

        r_h = v11.batch_r_h_from_input_ids(input_ids, tokenizer)
        ranks, tie_counts = filtered_ranks_raw_logits(
            logits.detach(), groundtruth, entity2id, r_h, labels,
            modes='tail', return_ties=True)
        total_rank.extend(ranks.detach().cpu().tolist())
        raw_tie_queries += int((tie_counts > 1).sum().item())
        max_raw_tie = max(max_raw_tie, int(tie_counts.max().item()))

        bar.set_postfix(loss=f'{loss.item():.4f}')
        bar.update(1)
    bar.close()

    metrics = v11.ranking_metrics(total_rank)
    metrics.update({
        'queries_with_raw_ties': raw_tie_queries,
        'max_raw_tie_size': max_raw_tie,
        'loss': total_loss / max(n_batch, 1),
        'cls_loss': total_cls / max(n_batch, 1),
        'struct_loss': total_struct / max(n_batch, 1),
    })
    return metrics



def miss_topk_hard_rank_loss(
    logits,
    heads,
    relations,
    labels,
    query2positives,
    relation_complex_weight,
    apply_mode='multi_or_complex',
    rank_threshold=3,
    topk=32,
    neg_k=8,
    margin=0.03,
):
    """Conservative logits-level hard repair.

    Only activates when the current training label is outside Top-rank_threshold. It avoids
    the v30 problem of pressing already-good queries and focuses on obvious miss-rank cases.
    Positives are train-only P_train(h,r), so no valid/test leakage is introduced.
    """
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
    multi_w = (pos_count > 1.0).float()
    complex_w = relation_complex_weight.to(device)[relations].float().clamp(0.0, 1.0)

    if apply_mode == 'all':
        sample_w = torch.ones(bsz, dtype=torch.float32, device=device)
    elif apply_mode == 'multi':
        sample_w = multi_w
    elif apply_mode == 'complex':
        sample_w = complex_w
    elif apply_mode == 'multi_or_complex':
        sample_w = torch.maximum(multi_w, complex_w)
    elif apply_mode == 'multi_and_complex':
        sample_w = multi_w * complex_w
    else:
        raise ValueError(f'Unknown hard_miss_apply_mode: {apply_mode}')

    with torch.no_grad():
        label_score = logits.detach().gather(1, labels.view(-1, 1))
        label_rank = (logits.detach() > label_score).sum(dim=1).float() + 1.0
        miss_w = (label_rank > float(rank_threshold)).float()
        masked = logits.detach().masked_fill(pos_mask, -1e9)
        k = min(max(int(topk), 1), num_entities)
        nk = min(max(int(neg_k), 1), k)
        hard_idx = torch.topk(masked, k=k, dim=-1).indices[:, :nk]

    hard_scores = logits.gather(1, hard_idx)
    pos_scores = torch.logsumexp(logits.masked_fill(~pos_mask, -1e9), dim=-1)
    per_sample = F.softplus(hard_scores - pos_scores.unsqueeze(1) + float(margin)).mean(dim=1)

    sample_w = sample_w * miss_w
    denom = sample_w.sum().clamp_min(1.0)
    loss = (per_sample * sample_w).sum() / denom
    active_ratio = (sample_w > 0).float().mean().detach()
    mean_label_rank = label_rank.mean().detach()
    return loss, active_ratio, mean_label_rank


def camp_late_decay_ratio(epoch, start_epoch=40, end_epoch=50, min_ratio=0.5):
    """Epoch is zero-based; start/end are human-readable one-based epoch numbers."""
    ep = int(epoch) + 1
    start_epoch = int(start_epoch)
    end_epoch = int(end_epoch)
    min_ratio = float(min_ratio)
    if ep < start_epoch:
        return 1.0
    if ep >= end_epoch:
        return min_ratio
    span = max(float(end_epoch - start_epoch), 1.0)
    p = float(ep - start_epoch) / span
    return 1.0 - (1.0 - min_ratio) * p

def train(model, bert, train_loader, valid_loader, test_loader, args, device, tokenizer, groundtruth, entity2id, query2positives, relation_complex_weight, qnc_loo_engine):
    criterion = CrossEntropyLoss(label_smoothing=args.label_smoothing)
    best_mrr = -1.0
    best_epoch = -1
    best_eval_cand_scale = args.eval_cand_scale
    base_loaded = getattr(args, '_base_loaded', False)

    if args.freeze_base_epochs > 0 and base_loaded:
        v11.set_base_trainability(model, False)
        print(f'[Freeze] base modules frozen for first {args.freeze_base_epochs} epochs because base checkpoint is loaded.')
    else:
        v11.set_base_trainability(model, True)
        if args.freeze_base_epochs > 0 and not base_loaded:
            print('[Freeze] freeze_base_epochs ignored because no base checkpoint was loaded.')

    optimizer = v11.build_optimizer(model, args)

    for epoch in range(args.epochs):
        if base_loaded and args.freeze_base_epochs > 0 and (epoch + 1) == args.freeze_base_epochs + 1:
            print('[Freeze] unfreezing base modules and rebuilding optimizer.')
            v11.set_base_trainability(model, True)
            optimizer = v11.build_optimizer(model, args)

        camp_scale = v11.scheduled_value(epoch, args.camp_scale_target, args.camp_start_epoch, args.camp_warmup_epochs)
        mp_lambda = v11.scheduled_value(epoch, args.lambda_mp_target, args.mp_start_epoch, args.mp_warmup_epochs)
        hard_miss_lambda_raw = v11.scheduled_value(epoch, args.hard_miss_lambda_target, args.hard_miss_start_epoch, args.hard_miss_warmup_epochs)
        ctx_scale = v11.scheduled_value(epoch, args.ctx_scale_target, args.ctx_start_epoch, args.ctx_warmup_epochs)
        cand_scale_raw = v11.scheduled_value(epoch, args.cand_scale_target, args.cand_start_epoch, args.cand_warmup_epochs)
        hard_miss_decay_ratio = camp_late_decay_ratio(epoch, args.late_decay_start_epoch, args.late_decay_end_epoch, args.hard_miss_min_ratio)
        cand_decay_ratio = camp_late_decay_ratio(epoch, args.late_decay_start_epoch, args.late_decay_end_epoch, args.cand_min_ratio)
        hard_miss_lambda = hard_miss_lambda_raw * hard_miss_decay_ratio
        cand_scale = cand_scale_raw * cand_decay_ratio
        hard_miss_margin_decay_ratio = camp_late_decay_ratio(epoch, args.late_decay_start_epoch, args.late_decay_end_epoch, args.hard_miss_margin_min_ratio)
        hard_miss_margin_runtime = args.hard_miss_margin * hard_miss_margin_decay_ratio
        args._runtime_eval_cand_scale = cand_scale

        model.train()
        train_loss = 0.0
        train_cls = 0.0
        train_struct = 0.0
        train_mp = 0.0
        train_hard_miss = 0.0
        train_gate_reg = 0.0
        aux_acc = defaultdict(float)
        n_batch = 0

        bar = tqdm(total=len(train_loader), desc=f'Epoch {epoch + 1}/{args.epochs}', ncols=150)
        for idx, batch in enumerate(train_loader):
            if args.smoke_batches and idx >= args.smoke_batches: break
            input_ids, heads, relations, labels = batch
            input_ids = input_ids.to(device)
            heads = heads.to(device)
            relations = relations.to(device)
            labels = labels.to(device)

            if epoch == 0 and idx == 0:
                import hashlib as _pair_hashlib
                triple_ids = torch.stack(
                    [heads, relations, labels], dim=1
                ).detach().cpu().contiguous()
                batch_hash = _pair_hashlib.sha256(
                    triple_ids.numpy().tobytes()
                ).hexdigest()
                print(
                    "[PAIR] FIRST_TRAIN_BATCH_SHA256",
                    batch_hash,
                    flush=True,
                )

            input_embeddings = v11.build_input_embeddings(bert, input_ids, device)

            qnc_override = qnc_loo_engine.context(
                heads.detach().cpu(),
                relations.detach().cpu(),
                labels.detach().cpu()
            ).to(device)

            logits, structure_loss, aux = model(
                input_embeddings,
                input_ids,
                heads,
                relations,
                labels,
                camp_scale=camp_scale,
                ctx_scale=ctx_scale,
                cand_scale=cand_scale,
                qnc_override=qnc_override,
            )

            classify_loss = criterion(logits, labels)
            if mp_lambda > 0:
                mp_loss, mp_active_ratio, mp_mean_pos = v11.weighted_multi_positive_softmax_loss(
                    logits, heads, relations, labels, query2positives, relation_complex_weight,
                    apply_mode=args.mp_apply_mode, target_mode=args.mp_target_mode
                )
            else:
                mp_loss = logits.new_tensor(0.0)
                mp_active_ratio = logits.new_tensor(0.0)
                mp_mean_pos = logits.new_tensor(1.0)

            if hard_miss_lambda > 0:
                hard_miss_loss, hard_miss_active_ratio, hard_miss_mean_rank = miss_topk_hard_rank_loss(
                    logits,
                    heads,
                    relations,
                    labels,
                    query2positives,
                    relation_complex_weight,
                    apply_mode=args.hard_miss_apply_mode,
                    rank_threshold=args.hard_miss_rank_threshold,
                    topk=args.hard_miss_topk,
                    neg_k=args.hard_miss_neg_k,
                    margin=hard_miss_margin_runtime,
                )
            else:
                hard_miss_loss = logits.new_tensor(0.0)
                hard_miss_active_ratio = logits.new_tensor(0.0)
                hard_miss_mean_rank = logits.new_tensor(0.0)

            gate_reg = aux['gate_reg_loss']
            loss = classify_loss + args.alpha * structure_loss + mp_lambda * mp_loss + hard_miss_lambda * hard_miss_loss + args.gamma_gate * gate_reg

            optimizer.zero_grad()
            loss.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

            train_loss += loss.item()
            train_cls += classify_loss.item()
            train_struct += structure_loss.item()
            train_mp += mp_loss.item()
            train_hard_miss += hard_miss_loss.item()
            train_gate_reg += gate_reg.item()
            for key in ['gate_mean', 'gate_std', 'complex_mean', 'head_shift_ratio', 'rel_shift_ratio',
                        'ctx_gate_mean', 'ctx_gate_std', 'ctx_complex_mean', 'ctx_shift_ratio', 'ctx_nonzero_ratio',
                        'cand_gate_mean', 'cand_reltype_scale_mean', 'cand_score_std', 'cand_shift_std']:
                aux_acc[key] += float(aux[key].item())
            aux_acc['mp_active_ratio'] += float(mp_active_ratio.item())
            aux_acc['mp_mean_pos'] += float(mp_mean_pos.item())
            aux_acc['hard_miss_active_ratio'] += float(hard_miss_active_ratio.item())
            aux_acc['hard_miss_mean_rank'] += float(hard_miss_mean_rank.item())
            n_batch += 1

            bar.set_postfix(
                loss=f'{loss.item():.4f}', ce=f'{classify_loss.item():.4f}', tr=f'{structure_loss.item():.4f}',
                mp=f'{mp_loss.item():.4f}', hm=f'{hard_miss_loss.item():.4f}', cs=f'{camp_scale:.4f}', qs=f'{ctx_scale:.4f}', cd=f'{cand_scale:.4f}', lm=f'{mp_lambda:.4f}', hl=f'{hard_miss_lambda:.4f}'
            )
            bar.update(1)
        bar.close()

        train_log = {
            'split': 'train', 'epoch': epoch + 1,
            'loss': train_loss / max(n_batch, 1),
            'cls_loss': train_cls / max(n_batch, 1),
            'struct_loss': train_struct / max(n_batch, 1),
            'mp_loss': train_mp / max(n_batch, 1),
            'hard_miss_loss': train_hard_miss / max(n_batch, 1),
            'gate_reg': train_gate_reg / max(n_batch, 1),
            'camp_scale': camp_scale,
            'ctx_scale': ctx_scale,
            'mp_lambda': mp_lambda,
            'cand_scale': cand_scale,
            'hard_miss_lambda': hard_miss_lambda,
            'hard_miss_decay_ratio': hard_miss_decay_ratio,
            'cand_decay_ratio': cand_decay_ratio,
        }
        for key, value in aux_acc.items():
            train_log[key] = value / max(n_batch, 1)

        print('[TRAIN]', json.dumps(train_log, ensure_ascii=False))
        v11.append_jsonl(args.record_file, train_log)
        if args.train_result_json_path:
            v11.append_jsonl(args.train_result_json_path, train_log)

        valid_metrics = evaluate_split(model, bert, valid_loader, criterion, args, device, tokenizer, groundtruth, entity2id, split_name='valid')
        valid_log = {'split': 'valid', 'epoch': epoch + 1, **valid_metrics}
        print('[VALID]', json.dumps(valid_log, ensure_ascii=False))
        v11.append_jsonl(args.record_file, valid_log)
        if args.valid_result_json_path:
            v11.append_jsonl(args.valid_result_json_path, valid_log)

        if valid_metrics['MRR'] > best_mrr:
            best_mrr = valid_metrics['MRR']
            best_epoch = epoch + 1
            v11.ensure_parent_dir(args.weight_path)
            save_state = model.state_dict()
            if any(torch.is_tensor(v) and not bool(torch.isfinite(v).all()) for v in save_state.values()):
                raise RuntimeError("STOP_NONFINITE_CHECKPOINT")
            torch.save(save_state, args.weight_path)
            best_eval_cand_scale = float(getattr(args, '_runtime_eval_cand_scale', args.eval_cand_scale))
            print(f'[SAVE] best model saved: epoch={best_epoch}, valid_MRR={best_mrr:.9f}, eval_cand_scale={best_eval_cand_scale:.6f}, path={args.weight_path}')

    print('=' * 80)
    print(f'BEST VALID: epoch={best_epoch}, MRR={best_mrr:.9f}')
    print('=' * 80)

    if os.path.exists(args.weight_path):
        state = torch.load(args.weight_path, map_location=device)
        model.load_state_dict(state, strict=True)
        print(f'[LOAD BEST] {args.weight_path}')

    args._runtime_eval_cand_scale = best_eval_cand_scale
    print('[PILOT] TEST_DISABLED_VALIDATION_ONLY')


def build_parser():
    parser = v11.build_parser()
    parser.description = 'FB15k-237 native4D CAMP-PEMLM: unified with WN/CoDEx-S protocol'
    parser.add_argument('--ctx_scale_target', type=float, default=0.03)
    parser.add_argument('--ctx_start_epoch', type=int, default=8)
    parser.add_argument('--ctx_warmup_epochs', type=int, default=12)
    parser.add_argument('--eval_ctx_scale', type=float, default=0.03)
    parser.add_argument('--ctx_dropout', type=float, default=0.05)
    parser.add_argument('--ctx_hidden_dim', type=int, default=128)
    parser.add_argument('--ctx_apply_mode', type=str, default='nontrivial', choices=['tail', 'nontrivial', 'all', 'none'])
    parser.add_argument('--cand_dim', type=int, default=128)
    parser.add_argument('--cand_scale_target', type=float, default=0.0050)
    parser.add_argument('--cand_start_epoch', type=int, default=30)
    parser.add_argument('--cand_warmup_epochs', type=int, default=10)
    parser.add_argument('--eval_cand_scale', type=float, default=0.0050)
    parser.add_argument('--cand_dropout', type=float, default=0.05)
    parser.add_argument('--cand_apply_mode', type=str, default='tail', choices=['tail', 'nontrivial', 'all', 'none'])
    parser.add_argument('--cand_temperature', type=float, default=2.0)
    parser.add_argument('--hard_miss_lambda_target', type=float, default=0.0012)
    parser.add_argument('--hard_miss_start_epoch', type=int, default=28)
    parser.add_argument('--hard_miss_warmup_epochs', type=int, default=10)
    parser.add_argument('--hard_miss_apply_mode', type=str, default='multi_or_complex', choices=['all', 'multi', 'complex', 'multi_or_complex', 'multi_and_complex'])
    parser.add_argument('--hard_miss_rank_threshold', type=int, default=4)
    parser.add_argument('--hard_miss_topk', type=int, default=48)
    parser.add_argument('--hard_miss_neg_k', type=int, default=8)
    parser.add_argument('--hard_miss_margin', type=float, default=0.020)
    parser.add_argument('--hard_miss_margin_min_ratio', type=float, default=0.90)
    parser.add_argument('--late_decay_start_epoch', type=int, default=40)
    parser.add_argument('--late_decay_end_epoch', type=int, default=50)
    parser.add_argument('--hard_miss_min_ratio', type=float, default=0.35)
    parser.add_argument('--cand_min_ratio', type=float, default=0.70)
    parser.add_argument('--eval_rel_bin_calib_scale', type=float, default=0.0015)
    parser.add_argument('--eval_rel_bin_n_to_one_discount', type=float, default=0.50)
    parser.add_argument('--reltype_1to1_scale', type=float, default=1.00)
    parser.add_argument('--reltype_1ton_scale', type=float, default=1.06)
    parser.add_argument('--reltype_nto1_scale', type=float, default=1.00)
    parser.add_argument('--reltype_nton_scale', type=float, default=1.06)
    parser.add_argument('--mp_target_mode', choices=['uniform', 'current_label'], default='uniform')
    parser.add_argument('--audit_init_path', type=str, default='')
    parser.add_argument('--smoke_batches', type=int, default=0)
    parser.add_argument('--audit_init_json', type=str, default='')
    return parser


def main():
    defaults = [
        ('--base_weight_path', 'parameter/WN18RR_PEMLM-F_BASE_paper50.pth'),
        ('--freeze_base_epochs', 5),
        ('--weight_path', 'parameter/WN18RR_CAMP_v87_ONLY_COMPLEX_seed2025.pth'),
        ('--record_file', 'record/WN18RR_CAMP_v87_ONLY_COMPLEX_seed2025.jsonl'),
        ('--test_result_json_path', 'record/WN18RR_CAMP_v87_ONLY_COMPLEX_seed2025_test.jsonl'),
        ('--camp_scale_target', 0.08),
        ('--camp_start_epoch', 5),
        ('--camp_warmup_epochs', 12),
        ('--eval_camp_scale', 0.08),
        ('--lambda_mp_target', 0.015),
        ('--mp_start_epoch', 10),
        ('--mp_warmup_epochs', 12),
        ('--mp_apply_mode', 'multi_or_complex'),
        ('--complex_mode', 'nontrivial'),
        ('--gamma_gate', 0.00005),
        ('--residual_dropout', 0.10),
        ('--ctx_scale_target', 0.03),
        ('--ctx_start_epoch', 8),
        ('--ctx_warmup_epochs', 12),
        ('--eval_ctx_scale', 0.03),
        ('--ctx_dropout', 0.05),
        ('--ctx_hidden_dim', 128),
        ('--ctx_apply_mode', 'nontrivial'),
        ('--cand_dim', 128),
        ('--cand_scale_target', 0.0050),
        ('--cand_start_epoch', 30),
        ('--cand_warmup_epochs', 10),
        ('--eval_cand_scale', 0.0050),
        ('--cand_dropout', 0.05),
        ('--cand_apply_mode', 'tail'),
        ('--cand_temperature', 2.0),
        ('--hard_miss_lambda_target', 0.0012),
        ('--hard_miss_start_epoch', 28),
        ('--hard_miss_warmup_epochs', 10),
        ('--hard_miss_apply_mode', 'multi_or_complex'),
        ('--hard_miss_rank_threshold', 4),
        ('--hard_miss_topk', 48),
        ('--hard_miss_neg_k', 8),
        ('--hard_miss_margin', 0.020),
        ('--late_decay_start_epoch', 40),
        ('--late_decay_end_epoch', 50),
        ('--hard_miss_min_ratio', 0.35),
        ('--cand_min_ratio', 0.70),
        ('--reltype_1to1_scale', 1.00),
        ('--reltype_1ton_scale', 1.06),
        ('--reltype_nto1_scale', 1.00),
        ('--reltype_nton_scale', 1.06),
    ]
    _inject_defaults(defaults)

    parser = build_parser()
    args = parser.parse_args()
    if args.base_weight_path or args.resume_path or args.freeze_base_epochs != 0:
        raise RuntimeError('Controlled baseline requires empty task/resume weights and freeze_base_epochs=0')
    if args.use_test_as_valid:
        raise RuntimeError('Test data must not be used as validation')
    if args.base_weight_path or args.resume_path or args.freeze_base_epochs:
        raise RuntimeError('New B1/B2 forbids warm-start, resume or base freezing')
    if args.use_test_as_valid:
        raise RuntimeError('TEST-AS-VALID forbidden')
    v11.set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')

    print('[Args]', json.dumps(vars(args), ensure_ascii=False, indent=2))
    print('[Device]', device)
    v11.ensure_parent_dir(args.weight_path)
    v11.ensure_parent_dir(args.record_file)

    train_data = read_triplets_from_txt(args.train_data_path)
    valid_data = read_triplets_from_txt(args.valid_data_path)
    test_data = []  # Validation-only pilot
    only_tail_train = v11.add_reverse_triples(train_data)
    only_tail_valid = v11.add_reverse_triples(valid_data)
    only_tail_test = []

    entity2id = read_entity(args.entity_path)
    relation2id = read_entity(args.relation2id)
    label_num = len(entity2id)
    relation_num = len(relation2id)
    print(f'[Data] train={len(only_tail_train)}, valid={len(only_tail_valid)}, test={len(only_tail_test)}')
    print(f'[Data] entities={label_num}, relations={relation_num}')

    groundtruth = count_groundtruth(only_tail_train, only_tail_valid, [])
    relation_profiles = v11.build_relation_type_profile(only_tail_train, relation2id)
    relation_complex_weight = v11.build_relation_complex_weight(relation_profiles, args.complex_mode).to(device)
    query2positives = v11.build_query2positives(only_tail_train, entity2id, relation2id)

    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    bert = BertModel.from_pretrained(args.model_path).to(device)
    new_word_embeddings_weight = torch.load(args.embedding_path, map_location='cpu')
    bert.embeddings.word_embeddings.weight = torch.nn.Parameter(new_word_embeddings_weight.to(device))

    entity_neighbor_ctx = build_entity_neighbor_context(
        only_tail_train,
        entity2id,
        relation2id,
        tokenizer,
        new_word_embeddings_weight,
        hidden_size=args.hidden_size,
        include_relation_hist=True,
    )
    cand_entity_sem = build_entity_semantic_matrix(
        entity2id,
        tokenizer,
        new_word_embeddings_weight,
        hidden_size=args.hidden_size,
    )
    relation_tail_prior = build_relation_tail_prior(
        only_tail_train,
        entity2id,
        relation2id,
    )


    print("[F1] Building target-excluded QNC engine", flush=True)

    relation_names = build_id2name(relation2id)
    reverse_ids = []

    for name in relation_names:
        inverse = name[3:] if name.startswith("/be") else "/be" + name
        if inverse not in relation2id or inverse == name:
            raise RuntimeError("Invalid reverse relation mapping")
        reverse_ids.append(relation2id[inverse])

    qnc_edges = [
        (entity2id[h], relation2id[r], entity2id[t])
        for h, r, t in only_tail_train
    ]

    relation_sem = torch.stack([
        safe_token_embedding(
            tokenizer, new_word_embeddings_weight,
            name, args.hidden_size
        )
        for name in relation_names
    ])

    qnc_loo_engine = LeaveOneOutQNC(
        qnc_edges, cand_entity_sem, relation_sem, reverse_ids
    )

    if not torch.allclose(
        qnc_loo_engine.full_context,
        entity_neighbor_ctx,
        rtol=1e-3, atol=2e-4
    ):
        raise RuntimeError("F1 QNC full-context parity failed")

    print("[F1] REAL_QNC_PARITY_PASS", flush=True)

    transe = ComplExN3(label_num, relation_num, args.embedding_size, groundtruth, entity2id)
    transe.set_training_positive_cache(query2positives)
    classifier = v11.Classifier(args.hidden_size, label_num)
    model = PEMLM_F_CAMP_QNC(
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
        entity_neighbor_ctx=entity_neighbor_ctx,
        ctx_hidden_dim=args.ctx_hidden_dim,
        ctx_dropout=args.ctx_dropout,
        ctx_apply_mode=args.ctx_apply_mode,
        cand_entity_sem=cand_entity_sem,
        cand_dim=args.cand_dim,
        cand_dropout=args.cand_dropout,
        cand_apply_mode=args.cand_apply_mode,
        cand_temperature=args.cand_temperature,
        relation_tail_prior=relation_tail_prior,
        rcp_query2positives=query2positives,
        reltype_1to1_scale=args.reltype_1to1_scale,
        reltype_1ton_scale=args.reltype_1ton_scale,
        reltype_nto1_scale=args.reltype_nto1_scale,
        reltype_nton_scale=args.reltype_nton_scale,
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

    train_input_ids, train_heads, train_relations, train_labels = get_data_from_rawdata_fusion(tokenizer, only_tail_train, entity2id, relation2id, 'tail-batch')
    valid_source = only_tail_valid
    valid_input_ids, valid_heads, valid_relations, valid_labels = get_data_from_rawdata_fusion(tokenizer, valid_source, entity2id, relation2id, 'tail-batch')
    # No test tokenization during pilot.

    train_dataset = OnlyTailDataset_fusion(train_input_ids, train_heads, train_relations, train_labels)
    valid_dataset = OnlyTailDataset_fusion(valid_input_ids, valid_heads, valid_relations, valid_labels)
    # No test dataset during pilot.


    # Independent RNG makes training order invariant to added modules.
    train_order_seed = 20261102 + int(args.seed)
    train_order_generator = torch.Generator()
    train_order_generator.manual_seed(train_order_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        generator=train_order_generator,
    )

    valid_loader = DataLoader(valid_dataset, batch_size=args.val_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = None

    # Save exact initialization BEFORE any optimizer step; used to align pure R2.
    if args.audit_init_path or args.audit_init_json:
        import hashlib
        sd = model.state_dict()
        def digest(tensors):
            h = hashlib.sha256()
            for name in sorted(tensors):
                t = tensors[name].detach().contiguous().cpu()
                h.update(name.encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
            return h.hexdigest()
        shared = {k:v for k,v in sd.items() if k.startswith(('bert.', 'classifier.', 'simplemlp.'))}
        rec = {'seed': args.seed, 'full_state_sha256': digest(sd),
               'shared_state_sha256': digest(shared),
               'shared_parameter_names': sorted(shared.keys()),
               'mp_target_mode': args.mp_target_mode}
        print('[INIT AUDIT]', json.dumps(rec, ensure_ascii=False), flush=True)
        if args.audit_init_path:
            v11.ensure_parent_dir(args.audit_init_path)
            if os.path.exists(args.audit_init_path):
                raise FileExistsError(args.audit_init_path)
            torch.save({k:v.detach().cpu() for k,v in sd.items()}, args.audit_init_path)
        if args.audit_init_json:
            v11.ensure_parent_dir(args.audit_init_json)
            with open(args.audit_init_json, 'x') as f: json.dump(rec, f, indent=2)


    # Synchronize stochastic training behavior after model construction.
    # This does not change the already-initialized model parameters.
    v11.set_seed(args.seed)
    print(
        "[PAIR] TRAIN_RNG_RESET",
        args.seed,
        "TRAIN_ORDER_SEED",
        train_order_seed,
        flush=True,
    )
    train(
        model, bert, train_loader, valid_loader,
        test_loader, args, device, tokenizer,
        groundtruth, entity2id, query2positives,
        relation_complex_weight, qnc_loo_engine
    )


if __name__ == '__main__':
    main()
