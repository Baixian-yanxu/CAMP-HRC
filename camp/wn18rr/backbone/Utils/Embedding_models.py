# -*- coding: utf-8 -*-

import math

import torch
import torch.nn.functional as F
from torch import nn


class TransE(nn.Module):
    def __init__(
        self,
        num_entities,
        num_relations,
        embedding_dim,
        groundtruth,
        entity2id,
        b=7.0,
        temperature=1.0,
        gain=1.0,
    ):
        super(TransE, self).__init__()
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.b = b
        self.temperature = temperature
        self.groundtruth = groundtruth
        self.entity2id = entity2id
        self.entities = range(len(entity2id))

        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)

        self.reset_parameters(gain=gain)

    def reset_parameters(self, gain=1.0):
        # Paper-style initialization: a = gain * sqrt(6 / dim).
        # This is more suitable for nn.Embedding than xavier over [num_entities, dim],
        # because xavier would become too small when num_entities is large.
        bound = float(gain) * math.sqrt(6.0 / float(self.embedding_dim))
        nn.init.uniform_(self.entity_embeddings.weight, -bound, bound)
        nn.init.uniform_(self.relation_embeddings.weight, -bound, bound)

    def forward(self, heads, relations, tails):
        head_embeddings = self.entity_embeddings(heads)
        relation_embeddings = self.relation_embeddings(relations)
        tail_embeddings = self.entity_embeddings(tails)
        return head_embeddings, relation_embeddings, tail_embeddings

    def InfoNCE_loss(self, heads, relations, labels, negative_nums):
        """Stable TransE-style contrastive loss.

        Fixes two issues in the previous implementation:
          1. denominator must include the positive score;
          2. negative embeddings must not be accessed through .data, otherwise
             structure embeddings receive weak / incomplete gradients.
        """
        device = heads.device
        batch_size = heads.size(0)

        h = self.entity_embeddings(heads)
        r = self.relation_embeddings(relations)
        t_pos = self.entity_embeddings(labels)

        query = F.normalize(h + r, p=2, dim=-1)
        pos = F.normalize(t_pos, p=2, dim=-1)
        pos_score = torch.sum(query * pos, dim=-1, keepdim=True)

        neg_ids = torch.randint(
            low=0,
            high=self.num_entities,
            size=(int(negative_nums),),
            device=device,
            dtype=torch.long,
        )
        neg_emb = self.entity_embeddings(neg_ids)
        neg_emb = F.normalize(neg_emb, p=2, dim=-1)
        neg_score = torch.matmul(query, neg_emb.transpose(0, 1))

        # If a sampled negative is actually the positive label of a batch item,
        # mask it out from the denominator.
        positive_as_negative = neg_ids.unsqueeze(0).eq(labels.unsqueeze(1))
        neg_score = neg_score.masked_fill(positive_as_negative, -1e4)

        logits = torch.cat([pos_score, neg_score], dim=1)
        logits = logits / max(float(self.temperature), 1e-6)
        targets = torch.zeros(batch_size, dtype=torch.long, device=device)

        return F.cross_entropy(logits, targets)

    def triplet_loss(self, heads, relations, labels, negative_nums=1):
        batch_size = heads.size(0)
        device = heads.device

        negative_indices = torch.randint(
            0,
            self.num_entities - 1,
            (batch_size, negative_nums),
            device=device,
            dtype=torch.long,
        )
        negative_indices = negative_indices + (negative_indices >= labels.unsqueeze(1)).long()

        h = self.entity_embeddings(heads)
        r = self.relation_embeddings(relations)
        pos_t = self.entity_embeddings(labels)
        neg_t = self.entity_embeddings(negative_indices)

        pos_score = self.score_function(h, r, pos_t)
        neg_score = self.score_function(
            h.unsqueeze(1).expand(-1, negative_nums, -1),
            r.unsqueeze(1).expand(-1, negative_nums, -1),
            neg_t,
        )

        margin = getattr(self, 'margin', 1.0)
        loss = F.relu(neg_score - pos_score.unsqueeze(1) + margin).mean()
        return loss

    def score_function(self, head_embeddings, relation_embeddings, tail_embeddings):
        return torch.cosine_similarity(head_embeddings + relation_embeddings, tail_embeddings, dim=-1)


class RotatE(nn.Module):
    """
    Drop-in replacement for TransE in the CAMP gated-fusion model.

    Interface contract (identical to TransE):
      - forward(heads, relations, tails) -> (head_vec, relation_vec, tail_vec),
        each [B, embedding_dim]; gate/struct_proj code needs zero change.
      - InfoNCE_loss(heads, relations, labels, negative_nums) -> scalar.

    Geometry: entity is a complex vector of K = embedding_dim // 2 components,
    stored as [real(K); imag(K)]. Relation is a phase theta of length K; its
    rotation operator is the unit complex (cos theta, sin theta). RotatE models
    t ~= h o r (complex elementwise product), which can express symmetric /
    anti-symmetric / inverse / composition / 1-N relations that plain
    translation (h + r ~= t) cannot.
    """

    def __init__(self, num_entities, num_relations, embedding_dim,
                 groundtruth, entity2id, b=7.0, temperature=1.0, gain=1.0):
        super(RotatE, self).__init__()
        assert embedding_dim % 2 == 0, "RotatE embedding_dim must be even."
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.k = embedding_dim // 2
        self.b = b
        self.temperature = temperature
        self.groundtruth = groundtruth
        self.entity2id = entity2id
        self.entities = range(len(entity2id))

        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim)
        self.relation_phase = nn.Embedding(num_relations, self.k)
        self.reset_parameters(gain=gain)

    def reset_parameters(self, gain=1.0):
        bound = float(gain) * math.sqrt(6.0 / float(self.embedding_dim))
        nn.init.uniform_(self.entity_embeddings.weight, -bound, bound)
        nn.init.uniform_(self.relation_phase.weight, -math.pi, math.pi)

    def _split(self, e):
        return e[..., :self.k], e[..., self.k:]

    def _rotate(self, h_re, h_im, theta):
        r_re, r_im = torch.cos(theta), torch.sin(theta)
        out_re = h_re * r_re - h_im * r_im
        out_im = h_re * r_im + h_im * r_re
        return out_re, out_im

    def _relation_vec(self, relations):
        theta = self.relation_phase(relations)
        return torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1)

    def forward(self, heads, relations, tails):
        head_embeddings = self.entity_embeddings(heads)
        relation_embeddings = self._relation_vec(relations)
        tail_embeddings = self.entity_embeddings(tails)
        return head_embeddings, relation_embeddings, tail_embeddings

    def InfoNCE_loss(self, heads, relations, labels, negative_nums):
        device = heads.device
        batch_size = heads.size(0)

        h = self.entity_embeddings(heads)
        theta = self.relation_phase(relations)
        t_pos = self.entity_embeddings(labels)

        h_re, h_im = self._split(h)
        q_re, q_im = self._rotate(h_re, h_im, theta)
        query = torch.cat([q_re, q_im], dim=-1)
        query = F.normalize(query, p=2, dim=-1)

        pos = F.normalize(t_pos, p=2, dim=-1)
        pos_score = torch.sum(query * pos, dim=-1, keepdim=True)

        neg_ids = torch.randint(
            low=0, high=self.num_entities,
            size=(int(negative_nums),), device=device, dtype=torch.long,
        )
        neg_emb = F.normalize(self.entity_embeddings(neg_ids), p=2, dim=-1)
        neg_score = torch.matmul(query, neg_emb.transpose(0, 1))

        positive_as_negative = neg_ids.unsqueeze(0).eq(labels.unsqueeze(1))
        neg_score = neg_score.masked_fill(positive_as_negative, -1e4)

        logits = torch.cat([pos_score, neg_score], dim=1)
        logits = logits / max(float(self.temperature), 1e-6)
        targets = torch.zeros(batch_size, dtype=torch.long, device=device)
        return F.cross_entropy(logits, targets)

    def score_function(self, head_embeddings, relation_embeddings, tail_embeddings):
        h_re, h_im = self._split(head_embeddings)
        r_re, r_im = self._split(relation_embeddings)
        out_re = h_re * r_re - h_im * r_im
        out_im = h_re * r_im + h_im * r_re
        rotated = torch.cat([out_re, out_im], dim=-1)
        return torch.cosine_similarity(rotated, tail_embeddings, dim=-1)


class ComplEx(nn.Module):
    """
    Drop-in replacement for TransE (complex bilinear geometry).

    Interface identical to TransE:
      forward(heads, relations, tails) -> (head_vec, relation_vec, tail_vec), each [B, dim]
      InfoNCE_loss(heads, relations, labels, negative_nums) -> scalar

    Geometry: entity/relation are complex vectors of K = dim//2 components stored
    as [real(K); imag(K)]. Score uses ComplEx bilinear form
    Re(<h, r, conj(t)>), which models symmetry (real r) and anti-symmetry
    (imaginary r) differently from RotatE's phase rotation.
    """

    def __init__(self, num_entities, num_relations, embedding_dim,
                 groundtruth, entity2id, b=7.0, temperature=1.0, gain=1.0):
        super(ComplEx, self).__init__()
        assert embedding_dim % 2 == 0, "ComplEx embedding_dim must be even."
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.k = embedding_dim // 2
        self.b = b
        self.temperature = temperature
        self.groundtruth = groundtruth
        self.entity2id = entity2id
        self.entities = range(len(entity2id))

        self.entity_embeddings = nn.Embedding(num_entities, embedding_dim)
        self.relation_embeddings = nn.Embedding(num_relations, embedding_dim)
        self.reset_parameters(gain=gain)

    def reset_parameters(self, gain=1.0):
        bound = float(gain) * math.sqrt(6.0 / float(self.embedding_dim))
        nn.init.uniform_(self.entity_embeddings.weight, -bound, bound)
        nn.init.uniform_(self.relation_embeddings.weight, -bound, bound)

    def _split(self, e):
        return e[..., :self.k], e[..., self.k:]

    def _complex_query(self, h, r):
        # (h_re + i h_im) * (r_re + i r_im)
        h_re, h_im = self._split(h)
        r_re, r_im = self._split(r)
        q_re = h_re * r_re - h_im * r_im
        q_im = h_re * r_im + h_im * r_re
        return torch.cat([q_re, q_im], dim=-1)

    def forward(self, heads, relations, tails):
        head_embeddings = self.entity_embeddings(heads)
        relation_embeddings = self.relation_embeddings(relations)
        tail_embeddings = self.entity_embeddings(tails)
        return head_embeddings, relation_embeddings, tail_embeddings


    def set_training_positive_cache(self, query2positives):
        if hasattr(self, 'training_positive_codes'):
            raise RuntimeError('Training-positive cache already set')
        if self.num_entities * self.num_relations * self.num_entities >= 2**63:
            raise ValueError('Positive-key encoding exceeds int64')
        encoded = set()
        for (head, relation), tails in query2positives.items():
            head, relation = int(head), int(relation)
            if not (0 <= head < self.num_entities and 0 <= relation < self.num_relations):
                raise ValueError('Training query ID out of range')
            for tail in tails:
                tail = int(tail)
                if not 0 <= tail < self.num_entities:
                    raise ValueError('Training tail ID out of range')
                encoded.add((head * self.num_relations + relation) * self.num_entities + tail)
        if not encoded:
            raise ValueError('Empty training-positive cache')
        self.register_buffer('training_positive_codes', torch.tensor(
            sorted(encoded), dtype=torch.long, device=self.entity_embeddings.weight.device))

    def known_training_positive_mask(self, heads, relations, labels, negative_ids):
        if not hasattr(self, 'training_positive_codes'):
            raise RuntimeError('Training-positive cache must be built from training triples')
        codes = self.training_positive_codes
        keys = ((heads[:, None] * self.num_relations + relations[:, None])
                * self.num_entities + negative_ids[None, :])
        positions = torch.searchsorted(codes, keys)
        known = (positions < codes.numel()) & (codes[positions.clamp_max(codes.numel() - 1)] == keys)
        return known | negative_ids[None, :].eq(labels[:, None])

    def InfoNCE_loss(self, heads, relations, labels, negative_nums):
        device = heads.device
        batch_size = heads.size(0)

        h = self.entity_embeddings(heads)
        r = self.relation_embeddings(relations)
        t_pos = self.entity_embeddings(labels)

        query = self._complex_query(h, r)
        query = F.normalize(query, p=2, dim=-1)
        pos = F.normalize(t_pos, p=2, dim=-1)
        pos_score = torch.sum(query * pos, dim=-1, keepdim=True)

        neg_ids = torch.randint(
            low=0, high=self.num_entities,
            size=(int(negative_nums),), device=device, dtype=torch.long,
        )
        neg_emb = F.normalize(self.entity_embeddings(neg_ids), p=2, dim=-1)
        neg_score = torch.matmul(query, neg_emb.transpose(0, 1))

        positive_as_negative = self.known_training_positive_mask(heads, relations, labels, neg_ids)
        neg_score = neg_score.masked_fill(positive_as_negative, -1e4)

        logits = torch.cat([pos_score, neg_score], dim=1)
        logits = logits / max(float(self.temperature), 1e-6)
        targets = torch.zeros(batch_size, dtype=torch.long, device=device)
        return F.cross_entropy(logits, targets)

    def score_function(self, head_embeddings, relation_embeddings, tail_embeddings):
        query = self._complex_query(head_embeddings, relation_embeddings)
        return torch.cosine_similarity(query, tail_embeddings, dim=-1)


