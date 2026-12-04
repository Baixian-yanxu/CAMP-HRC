from pathlib import Path
import hashlib
import json
import sys
import torch


class LeaveOneOutQNC:
    def __init__(self, edges, entity_sem, relation_sem, reverse):
        self.entity_sem = entity_sem.float().cpu()
        self.relation_sem = relation_sem.float().cpu()
        self.reverse = torch.as_tensor(reverse, dtype=torch.long)

        e = torch.as_tensor(edges, dtype=torch.long)
        if e.ndim != 2 or e.shape[1] != 3 or not len(e):
            raise ValueError("Invalid edges")

        self.n, self.d = self.entity_sem.shape
        self.nr = self.relation_sem.shape[0]

        if self.relation_sem.shape[1] != self.d:
            raise ValueError("Semantic dimension mismatch")
        if len(self.reverse) != self.nr:
            raise ValueError("Reverse mapping mismatch")

        if (self.reverse[self.reverse] != torch.arange(self.nr)).any():
            raise ValueError("Reverse mapping is not involutive")

        h, r, t = e.unbind(1)
        if (h < 0).any() or (h >= self.n).any():
            raise ValueError("Invalid head")
        if (t < 0).any() or (t >= self.n).any():
            raise ValueError("Invalid tail")
        if (r < 0).any() or (r >= self.nr).any():
            raise ValueError("Invalid relation")

        edge_set = {tuple(x) for x in e.tolist()}
        if len(edge_set) != len(e):
            raise ValueError("Duplicate directed edges")

        for a, b, c in edge_set:
            if (c, int(self.reverse[b]), a) not in edge_set:
                raise ValueError("Reverse edge missing")

        keys = (h * self.nr + r) * self.n + t
        self.keys = torch.sort(keys).values

        self.count = torch.bincount(h, minlength=self.n).float()

        self.sum_entity = torch.zeros(self.n, self.d)
        self.sum_relation = torch.zeros(self.n, self.d)
        self.hist = torch.zeros(self.n, self.nr)

        self.sum_entity.index_add_(0, h, self.entity_sem[t])
        self.sum_relation.index_add_(0, h, self.relation_sem[r])
        self.hist.index_put_(
            (h, r), torch.ones(len(h)), accumulate=True
        )

        observed = self.count > 0
        dense = torch.cat([
            self.sum_entity[observed] / self.count[observed, None],
            self.sum_relation[observed] / self.count[observed, None]
        ], dim=1)

        self.mean = dense.mean(dim=0)
        self.std = dense.std(dim=0).clamp_min(1e-6)

        self.full_context = self._compose(
            self.count, self.sum_entity,
            self.sum_relation, self.hist
        )

    def _compose(self, count, sum_e, sum_r, hist):
        out = torch.zeros(len(count), 2 * self.d + self.nr)
        active = count > 0

        if active.any():
            dense = torch.cat([
                sum_e[active] / count[active, None],
                sum_r[active] / count[active, None]
            ], dim=1)

            out[active, :2 * self.d] = (
                dense - self.mean
            ) / self.std

            out[active, 2 * self.d:] = (
                hist[active] /
                hist[active].sum(dim=1, keepdim=True).clamp_min(1)
            )

        return out

    def context(self, heads, relations=None, tails=None):
        h = torch.as_tensor(heads, dtype=torch.long).view(-1)

        if (h < 0).any() or (h >= self.n).any():
            raise ValueError("Invalid head IDs")

        if relations is None and tails is None:
            return self.full_context[h].clone()

        if relations is None or tails is None:
            raise ValueError("Relations and tails required together")

        r = torch.as_tensor(relations, dtype=torch.long).view(-1)
        t = torch.as_tensor(tails, dtype=torch.long).view(-1)

        if len(h) != len(r) or len(h) != len(t):
            raise ValueError("Batch size mismatch")
        if (r < 0).any() or (r >= self.nr).any():
            raise ValueError("Invalid relation IDs")
        if (t < 0).any() or (t >= self.n).any():
            raise ValueError("Invalid tail IDs")

        keys = (h * self.nr + r) * self.n + t
        positions = torch.searchsorted(self.keys, keys)
        safe = positions.clamp(max=len(self.keys)-1)

        if not torch.all(
            (positions < len(self.keys)) &
            (self.keys[safe] == keys)
        ):
            raise ValueError("Training target is not a known edge")

        inverse_r = self.reverse[r]
        self_loop = (h == t) & (inverse_r != r)
        loop_f = self_loop.float()

        count = self.count[h].clone()
        sum_e = self.sum_entity[h].clone()
        sum_r = self.sum_relation[h].clone()
        hist = self.hist[h].clone()

        count -= 1.0 + loop_f

        sum_e -= (
            self.entity_sem[t] * (1.0 + loop_f[:, None])
        )

        sum_r -= self.relation_sem[r]
        sum_r -= self.relation_sem[inverse_r] * loop_f[:, None]

        hist.scatter_add_(
            1, r[:, None],
            -torch.ones(len(h), 1)
        )
        hist.scatter_add_(
            1, inverse_r[:, None],
            -loop_f[:, None]
        )

        if (count < 0).any() or (hist < -1e-5).any():
            raise ValueError("Negative visible degree")

        if not torch.allclose(hist.sum(dim=1), count, atol=1e-5):
            raise ValueError("Histogram count mismatch")

        return self._compose(count, sum_e, sum_r, hist)


def slow_reference(engine, edges, query):
    h, r, t = query
    inverse = (t, int(engine.reverse[r]), h)
    blocked = {query, inverse}

    kept = [
        (a, b, c) for a, b, c in edges
        if a == h and (a, b, c) not in blocked
    ]

    if not kept:
        return torch.zeros(2 * engine.d + engine.nr)

    e = torch.stack([engine.entity_sem[c] for _, _, c in kept])
    rel = torch.stack([engine.relation_sem[b] for _, b, _ in kept])

    hist = torch.zeros(engine.nr)
    for _, b, _ in kept:
        hist[b] += 1

    dense = torch.cat([e.mean(0), rel.mean(0)])
    return torch.cat([
        (dense-engine.mean)/engine.std,
        hist/hist.sum()
    ])


def synthetic_check():
    edges = [
        (0,0,1), (1,1,0),
        (0,0,2), (2,1,0),
        (0,2,0), (0,3,0),
        (3,0,4), (4,1,3)
    ]

    entity_sem = torch.arange(40).reshape(5,8).float() / 19
    relation_sem = torch.arange(32).reshape(4,8).float() / 13

    engine = LeaveOneOutQNC(
        edges, entity_sem, relation_sem, [1,0,3,2]
    )

    for query in [(0,0,1), (0,0,2), (0,2,0), (3,0,4)]:
        h,r,t = query
        actual = engine.context([h], [r], [t])[0]
        expected = slow_reference(engine, edges, query)

        if not torch.allclose(actual, expected, atol=1e-5):
            raise AssertionError("Leave-one-out mismatch: " + str(query))

    if engine.context([3], [0], [4]).abs().max().item() != 0:
        raise AssertionError("Zero-support fallback failure")

    if not torch.allclose(
        engine.context([0,1,2,3,4]),
        engine.full_context
    ):
        raise AssertionError("Inference full-context mismatch")

    print("QNC_SYNTHETIC_NUMERICAL_PASS")


def real_graph_check(work):
    data = work.parent / "data/WN18RR/train.tsv"
    expected_hash = (
        "038612e783c215ee5f3ca9fbfca27b8d0739be1028fe4ee7c174aecf0b83d5df"
    )

    if hashlib.sha256(data.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("Train data hash changed")

    rows = []
    with data.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) != 3:
                    raise ValueError("Malformed train triple")
                rows.append(tuple(parts))

    if len(rows) != 86835:
        raise ValueError("Unexpected training data size")

    entity_names = sorted({x for h,r,t in rows for x in (h,t)})
    rel_names = sorted({r for h,r,t in rows})
    entity_id = {x:i for i,x in enumerate(entity_names)}

    relation_labels = (
        ["F:" + r for r in rel_names] +
        ["R:" + r for r in rel_names]
    )
    relation_id = {x:i for i,x in enumerate(relation_labels)}

    nrel = len(rel_names)
    reverse = [
        i + nrel for i in range(nrel)
    ] + [
        i for i in range(nrel)
    ]

    edges = []
    for h,r,t in rows:
        edges.append((
            entity_id[h], relation_id["F:" + r], entity_id[t]
        ))
        edges.append((
            entity_id[t], relation_id["R:" + r], entity_id[h]
        ))

    # Synthetic vectors only for testing the numerical engine.
    # These are NOT CAMP's real 768-dimensional semantic embeddings.
    n = len(entity_names)
    d = 8
    entity_sem = torch.sin(
        (torch.arange(n).float()[:,None] + 1) *
        (torch.arange(d).float()[None,:] + 1) * 0.001
    )
    relation_sem = torch.cos(
        (torch.arange(2*nrel).float()[:,None] + 1) *
        (torch.arange(d).float()[None,:] + 1) * 0.03
    )

    engine = LeaveOneOutQNC(
        edges, entity_sem, relation_sem, reverse
    )

    e = torch.as_tensor(edges, dtype=torch.long)
    h,r,t = e.unbind(1)

    # No self-loop special case is needed for support counts:
    # the current (h,r,t) contributes exactly one same-relation edge.
    support = engine.hist[h,r] - 1
    zero_count = int((support == 0).sum().item())

    if zero_count != 78111:
        raise AssertionError(
            "Train zero-support count mismatch: " + str(zero_count)
        )

    checked = engine.context(h[:256], r[:256], t[:256])
    if not torch.isfinite(checked).all():
        raise AssertionError("Non-finite leave-one-out QNC")

    report = {
        "synthetic_numerical_checks": True,
        "real_graph_checks": True,
        "directed_train": len(edges),
        "train_zero_support": zero_count,
        "real_graph_test_dimension": d,
        "real_camp_semantics_loaded": False,
        "neural_forward_integrated": False,
        "validation_mrr_measured": False
    }

    out = work / "method_v1/qnc_loo_check_v1.json"
    if out.exists():
        raise FileExistsError("Report exists; not overwritten")

    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print("CAMP_QNC_LOO_NUMERICAL_PASS")


if __name__ == "__main__":
    work = Path(sys.argv[1])
    synthetic_check()
    real_graph_check(work)
