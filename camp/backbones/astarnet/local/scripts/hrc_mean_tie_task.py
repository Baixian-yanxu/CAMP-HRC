import torch
from torchdrug import core, tasks
from torchdrug.core import Registry as R


@R.register("tasks.HRCMeanTieKnowledgeGraphCompletion")
class HRCMeanTieKnowledgeGraphCompletion(tasks.KnowledgeGraphCompletion, core.Configurable):
    """
    A*Net's official KGC training objective with the project's mean-tie filtered
    ranking convention for VALID checkpoint selection.

    The model, negative sampling, BCE objective, graph construction and optimizer
    remain the TorchDrug/A*Net implementations. Only the evaluation rank changes:
    exact score ties receive their average rank, matching the HRC evaluator.
    """

    _option_members = {"criterion", "metric"}

    def __init__(
        self,
        model,
        criterion="bce",
        metric=("mr", "mrr", "hits@1", "hits@3", "hits@10"),
        num_negative=128,
        margin=6,
        adversarial_temperature=0,
        strict_negative=True,
        fact_ratio=None,
        sample_weight=True,
        filtered_ranking=True,
        full_batch_eval=False,
    ):
        super().__init__(
            model=model,
            criterion=criterion,
            metric=metric,
            num_negative=num_negative,
            margin=margin,
            adversarial_temperature=adversarial_temperature,
            strict_negative=strict_negative,
            fact_ratio=fact_ratio,
            sample_weight=sample_weight,
            filtered_ranking=filtered_ranking,
            full_batch_eval=full_batch_eval,
        )

    def evaluate(self, pred, target):
        mask, target_index = target
        positive_score = pred.gather(-1, target_index.unsqueeze(-1))

        if self.filtered_ranking:
            valid = mask
        else:
            valid = torch.ones_like(pred, dtype=torch.bool)

        greater = ((pred > positive_score) & valid).sum(dim=-1).to(torch.float32)
        tied_negative = ((pred == positive_score) & valid).sum(dim=-1).to(torch.float32)

        # Gold is excluded from `mask`, so add its one-based position explicitly.
        rank = greater + 1.0 + 0.5 * tied_negative

        metric = {}
        for name in self.metric:
            if name == "mr":
                value = rank.mean()
            elif name == "mrr":
                value = (1.0 / rank).mean()
            elif name.startswith("hits@"):
                threshold = int(name[5:])
                value = (rank <= threshold).to(torch.float32).mean()
            else:
                raise ValueError(f"Unknown metric `{name}`")
            metric[tasks._get_metric_name(name)] = value
        return metric
