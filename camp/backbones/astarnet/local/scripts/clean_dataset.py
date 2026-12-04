from pathlib import Path
from torchdrug import data
from torch.utils import data as torch_data


def read_tsv(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, 1):
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 3 or not all(parts):
                raise RuntimeError(f"Malformed triple at {path}:{line_no}: {parts}")
            rows.append(tuple(parts))
    if len(rows) != len(set(rows)):
        raise RuntimeError(f"Duplicate triples in {path}")
    return rows


def read_vocab(path):
    values = [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines()]
    if not values or any(not x for x in values) or len(values) != len(set(values)):
        raise RuntimeError(f"Invalid vocabulary: {path}")
    return values


class CleanWN18RR(data.KnowledgeGraphDataset):
    """
    Clean WN18RR adapter for TorchDrug/A*Net.

    Dataset graph order is TRAIN, VALID, [TEST]. TorchDrug's KGC task uses
    VALID/TEST indices only as labels/filter facts and constructs fact_graph
    from TRAIN only. TEST is not loaded when include_test=False.
    """

    def __init__(self, data_dir, test_path=None, include_test=False):
        self.data_dir = Path(data_dir).resolve()
        self.train_rows = read_tsv(self.data_dir / "train.tsv")
        self.valid_rows = read_tsv(self.data_dir / "valid_filter.tsv")
        self.test_rows = read_tsv(test_path) if include_test else []

        train_set = set(self.train_rows)
        valid_set = set(self.valid_rows)
        if train_set & valid_set:
            raise RuntimeError("TRAIN/VALID overlap detected")
        if include_test:
            test_set = set(self.test_rows)
            if train_set & test_set or valid_set & test_set:
                raise RuntimeError("TRAIN/VALID/TEST overlap detected")

        self.entity_names = read_vocab(self.data_dir / "entities.txt")
        self.directed_relation_names = read_vocab(self.data_dir / "reverse_relations.txt")

        if len(self.entity_names) != 40943:
            raise RuntimeError(f"Expected 40943 entities, got {len(self.entity_names)}")
        if len(self.directed_relation_names) != 22:
            raise RuntimeError(f"Expected 22 directed relation names, got {len(self.directed_relation_names)}")

        self.entity2id = {name: i for i, name in enumerate(self.entity_names)}
        self.directed_relation2id = {
            name: i for i, name in enumerate(self.directed_relation_names)
        }
        self.relation_names = self.directed_relation_names[:11]
        self.relation2id = {name: i for i, name in enumerate(self.relation_names)}

        # This exact ordering is required by A*Net's r + num_relation inverse convention
        # and by the uploaded HRC calibration tables.
        for i, rel in enumerate(self.relation_names):
            inverse = "be" + rel
            if self.directed_relation_names[i] != rel:
                raise RuntimeError("Original relation order changed")
            if self.directed_relation2id.get(inverse) != i + 11:
                raise RuntimeError(f"Inverse relation index mismatch for {rel}: {inverse}")

        all_rows = self.train_rows + self.valid_rows + self.test_rows
        triplets = []
        for h, r, t in all_rows:
            if h not in self.entity2id or t not in self.entity2id:
                raise RuntimeError(f"Unknown entity in triple {(h, r, t)}")
            if r not in self.relation2id:
                raise RuntimeError(f"Unknown direct relation in triple {(h, r, t)}")
            # TorchDrug KnowledgeGraphDataset expects columns (head, tail, relation).
            triplets.append((self.entity2id[h], self.entity2id[t], self.relation2id[r]))

        self.load_triplet(
            triplets,
            inv_entity_vocab=self.entity2id,
            inv_relation_vocab=self.relation2id,
        )
        self.num_samples = [len(self.train_rows), len(self.valid_rows), len(self.test_rows)]

        expected = [86835, 2824, 2924]
        actual = [len(self.train_rows), len(self.valid_rows), len(self.test_rows)]
        if include_test and actual != expected:
            raise RuntimeError(f"Clean split counts mismatch: {actual} != {expected}")
        if not include_test and actual != expected[:2] + [0]:
            raise RuntimeError(f"Train/VALID split counts mismatch: {actual}")

        if self.num_entity != 40943 or self.num_relation != 11:
            raise RuntimeError(
                f"Unexpected TorchDrug graph dimensions: E={self.num_entity}, R={self.num_relation}"
            )

    def split(self):
        offset = 0
        splits = []
        for count in self.num_samples:
            splits.append(torch_data.Subset(self, range(offset, offset + count)))
            offset += count
        if offset != len(self):
            raise RuntimeError("Dataset split offsets do not cover the graph")
        return tuple(splits)
