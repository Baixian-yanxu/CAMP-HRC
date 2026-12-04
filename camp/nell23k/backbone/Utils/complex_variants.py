# ComplEx variants for CAMP-PEMLM (single-variable ablations on top of v131).
import torch
import torch.nn.functional as F
from Utils.Embedding_models import ComplEx


class ComplExN3(ComplEx):
    # ComplEx + N3 nuclear-norm regularization (Lacroix et al., ICML 2018).
    n3_lambda = 0.005

    def _n3(self, e):
        re, im = self._split(e)
        mod = torch.sqrt(re * re + im * im + 1e-12)
        return mod.pow(3).sum(dim=-1)

    def InfoNCE_loss(self, heads, relations, labels, negative_nums):
        base = super().InfoNCE_loss(heads, relations, labels, negative_nums)
        h = self.entity_embeddings(heads)
        r = self.relation_embeddings(relations)
        t = self.entity_embeddings(labels)
        reg = (self._n3(h) + self._n3(r) + self._n3(t)).mean()
        return base + self.n3_lambda * reg


class ComplExAdv(ComplEx):
    # ComplEx + self-adversarial negative sampling (RotatE paper, ICLR 2019).
    adv_temperature = 1.0

    def InfoNCE_loss(self, heads, relations, labels, negative_nums):
        device = heads.device
        h = self.entity_embeddings(heads)
        r = self.relation_embeddings(relations)
        t_pos = self.entity_embeddings(labels)

        query = F.normalize(self._complex_query(h, r), p=2, dim=-1)
        pos = F.normalize(t_pos, p=2, dim=-1)
        pos_score = (query * pos).sum(dim=-1)

        neg_ids = torch.randint(0, self.num_entities, (int(negative_nums),), device=device)
        neg_emb = F.normalize(self.entity_embeddings(neg_ids), p=2, dim=-1)
        neg_score = torch.matmul(query, neg_emb.t())
        pin = neg_ids.unsqueeze(0).eq(labels.unsqueeze(1))
        neg_score = neg_score.masked_fill(pin, -1e4)

        tau = max(float(self.temperature), 1e-6)
        w = F.softmax(neg_score * float(self.adv_temperature), dim=1).detach()
        pos_loss = -F.logsigmoid(pos_score / tau)
        neg_loss = -(w * F.logsigmoid(-neg_score / tau)).sum(dim=1)
        return (pos_loss + neg_loss).mean()
