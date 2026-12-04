# CAMP-HRC: Knowledge Graph Completion with Hierarchical Relation-Conditioned Calibration

[Overview](#overview) · [Repository](#repository-organization) · [Datasets](#datasets) · [Installation](#installation) · [Training](#training) · [Results](#results) · [Additional experiments](#additional-experiments)

## TL;DR

CAMP combines cardinality-aware semantic–structural query modeling with multi-positive learning. HRC calibrates the scores of a frozen backbone using training-graph tail frequencies, cross-relation incidence counts, and directed-role evidence.

## Overview

<p align="center"><img src="figures/Figure2.png" width="100%" alt="CAMP-HRC framework"></p>

<p align="center">Overall framework of CAMP-HRC. <a href="figures/Figure2.pdf">PDF</a></p>

CAMP conditions semantic–structural fusion on directed relation types and query-specific counts, incorporates query neighborhood context, and scores all candidate entities using a BERT-based predictor. An auxiliary multi-positive objective supervises the distinct known training tails of eligible queries, in addition to the current-tail classification objective.

After training, HRC keeps the backbone frozen and applies three stages to enabled directed one-to-many relations:

1. Tail-frequency prior across four bins: 0, 1, 2–3, and ≥4.
2. Cross-relation calibration within each bin, using incidence-count groups 0, 1–2, 3–9, and ≥10.
3. Directed-role refinement within the resulting joint cells.

The second and third stages preserve bin and cell probability mass, respectively, under the numerical conditions specified in Section 3.4 of the paper. Other relation directions retain their RAW scores.

<p align="center"><img src="figures/Figure1.png" width="85%" alt="Motivation"></p>
<p align="center">Motivation for HRC. <a href="figures/Figure1.pdf">PDF</a></p>

<p align="center"><img src="figures/Figure3.png" width="85%" alt="Hierarchical calibration"></p>
<p align="center">Three scales of probability adjustment. <a href="figures/Figure3.pdf">PDF</a></p>

## Repository organization

```text
CAMP-HRC/
├── configs/         # Hyperparameters and experimental configurations
├── figures/         # Figures 1–8 (PNG previews and original PDFs)
├── camp/
│   ├── wn18rr/      # WN18RR predictor and HRC implementation
│   ├── fb15k237/    # FB15k-237 implementation
│   ├── nell23k/     # NELL23K implementation
│   ├── nell995/     # NELL995 implementation
│   ├── variants/    # MP and low-resource source differences
│   └── backbones/   # SimKGC and A*Net transfer source
├── scripts/         # Main training launchers
├── tools/           # Variant preparation and analysis source
├── README.md
└── environment.yml
```

Core HRC functions are located in `cardinality_calibration.py` and `typed_role.py` (and the general-dataset counterparts where applicable).

## Datasets

The prepared graph splits are under the corresponding `camp/<dataset>/backbone/data/` directories. WN18RR and FB15k-237 use the filtered test splits described in Section 4.1.1; do not substitute the complete benchmark splits when comparing the reported numbers. NELL23K includes its original test triples, and NELL995 includes the original test file. The evaluation code must use the matching entity and relation mappings.

All training positives, neighborhood features and calibration statistics must be constructed from the training graph only. Validation is used for checkpoint selection; test triples must not update the model or calibration statistics.

See Acknowledgements and usage for third-party data and code licensing considerations.

## Installation

```bash
conda env create -f environment.yml
conda activate camp-hrc
```

Core dependencies are listed in `environment.yml`. Dependency versions are not fully pinned, and the environment has not been verified end to end. Ensure compatibility with the original CUDA, PyTorch and Transformers versions. A*Net requires its own dependencies and setup scripts.

### Required external assets

Large pretrained assets are not distributed with this repository. Obtain the matching frozen BERT foundation and dataset-specific pre-encoded semantic embedding matrices before training. A complete download or regeneration procedure for these assets is not yet provided. The WN18RR manifest `camp/wn18rr/EXTERNAL_ASSET_SHA256.json` records the expected paths and hashes, including:

- `camp/wn18rr/backbone/local_models/bert-base-uncased/pytorch_model.bin`
- `camp/wn18rr/backbone/model/WN18RR_word_embeddings.pt`

FB15k-237 requires its original `FB15k237_word_embeddings_SAFE61.pt` and matching tokenizer/foundation assets in the locations expected by its source configuration. For NELL23K and NELL995, place the exact `word_embeddings.pt` under `camp/<dataset>/backbone/model/<dataset>/` alongside the tokenizer and semantic asset manifest. The `pilot_prepare.py` script provides preprocessing logic and requires the corresponding inputs and foundation assets.

Use matching embeddings and verify the provided hashes for reproducibility. Trained checkpoints are not included.

## Training

Run the following dataset-specific training commands after preparing the required external assets. Use absolute output paths for WN18RR and FB15k-237.

```bash
bash scripts/train_wn18rr.sh 59 /absolute/path/to/output
bash scripts/train_fb15k237.sh 42 /absolute/path/to/output
bash scripts/train_nell23k.sh 57
bash scripts/train_nell995.sh 57
```

Each command launches a single run. Use the corresponding experiment configurations and seeds for multi-run evaluation. Evaluation and transfer scripts require matching checkpoints and local path configuration.

### Main experiment configurations

| Hyperparameter | WN18RR | FB15k-237 | NELL23K | NELL995 |
|---|---:|---:|---:|---:|
| Epochs | 50 | 50 | 80 | 50 |
| Training batch size | 512 | 512 | 512 | 256 |
| Validation batch size | 128 | 256 | 64 | 32 |

Shared settings (paper Table 2): Adam; embedding dimension 768; ComplEx learning rate 0.001; other learning rate 0.00003; 2048 structural negatives; label-smoothing coefficient 0.9; structural loss weight 2.0; uniform MP target weight 0.015; gate penalty weight 0.00005.

### Evaluation protocol

Select the checkpoint with the highest validation MRR before calibration. Evaluate RAW and FULL on the same frozen checkpoint and test queries. Report filtered head and tail prediction using inverse relations, with the ranking and tie conventions specified in the paper. Main results use five runs per dataset; the WN18RR HRC scoring ablation uses 15 shared checkpoints.

## Results

Paired RAW and FULL results reported in Tables 3 and 4 of the paper, averaged over five runs per dataset.

| Dataset | Scoring | MRR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---:|---:|---:|---:|
| WN18RR | RAW | 0.548 | 0.502 | 0.564 | 0.637 |
| WN18RR | FULL | **0.588** | **0.536** | **0.608** | **0.693** |
| FB15k-237 | RAW | 0.334 | 0.242 | 0.366 | 0.514 |
| FB15k-237 | FULL | **0.350** | **0.257** | **0.386** | **0.537** |
| NELL23K | RAW | 0.227 | — | — | 0.379 |
| NELL23K | FULL | **0.239** | — | — | **0.396** |
| NELL995 | RAW | 0.528 | — | — | 0.640 |
| NELL995 | FULL | **0.541** | — | — | **0.653** |

<p align="center"><img src="figures/Figure4.png" width="85%" alt="Main results"></p>
<p align="center"><a href="figures/Figure4.pdf">PDF</a></p>

## Additional experiments

### HRC ablations and controls

Nine scoring variants are evaluated on the same 15 frozen WN18RR checkpoints. See Table 5 and the original evaluation implementation in `camp/wn18rr/` for the scoring rules and `tools/relation_analysis/` for the paired analysis source.

<p align="center"><img src="figures/Figure5.png" width="90%" alt="HRC ablation"></p>
<p align="center"><a href="figures/Figure5.pdf">PDF</a></p>

### Multi-positive training controls

The three MP variants (full MP, MP off, and current-label control) are provided as source overlays. To prepare a variant:

```bash
python tools/prepare_variant.py mp/MP_OFF /absolute/path/to/variant
```

The variant needs its matching external model assets. Use the original training entry point inside the reconstructed directory.

### Relation-wise calibration analysis

The relation-wise rank-capture and significance-test source is in `tools/relation_analysis/`. Generate ranks using matching checkpoints and configure local paths before analysis. Precomputed ranks are not included.

<p align="center"><img src="figures/Figure6.png" width="90%" alt="Relation-wise analysis"></p>
<p align="center"><a href="figures/Figure6.pdf">PDF</a></p>

### Low-resource experiments

The implementations for the 20%, 40%, 60% and 80% training subsets are provided as source overlays in `camp/variants/low_resource/`; the full-resource implementation is in `camp/wn18rr/`.

```bash
python tools/prepare_variant.py low_resource/LR20 /absolute/path/to/variant
```

<p align="center"><img src="figures/Figure7.png" width="90%" alt="Low-resource experiment"></p>
<p align="center"><a href="figures/Figure7.pdf">PDF</a></p>

### Computational efficiency

The benchmark implementation is in `tools/efficiency/`. For scoring and filtered ranking of 5,648 validation queries on an RTX 4090, the paper reports additional HRC cost of 0.143 s and 0.084 GiB peak allocated GPU memory.

### Cross-backbone transfer

HRC is applied to frozen SimKGC and A*Net backbones. The backbone implementations and transfer drivers are in `camp/backbones/`. The following values are from Table 10 of the paper.

| Backbone | Scoring | MRR (mean ± SD) | Hits@1 | Hits@3 | Hits@10 | MR |
|---|---|---:|---:|---:|---:|---:|
| SimKGC | RAW | 0.633 ± 0.019 | 0.534 | 0.701 | 0.806 | 133.420 |
| SimKGC | FULL | 0.650 ± 0.019 | 0.550 | 0.720 | 0.823 | 96.194 |
| SimKGC | GRAPH | 0.638 ± 0.018 | 0.540 | 0.705 | 0.809 | 112.233 |
| SimKGC | GRAPH + FULL | 0.656 ± 0.017 | 0.557 | 0.724 | 0.826 | 82.935 |
| A*Net | RAW | 0.581 ± 0.004 | 0.521 | 0.611 | 0.700 | 2020.048 |
| A*Net | FULL | 0.584 ± 0.004 | 0.524 | 0.613 | 0.701 | 1290.529 |

<p align="center"><img src="figures/Figure8.png" width="90%" alt="Cross-backbone transfer"></p>
<p align="center"><a href="figures/Figure8.pdf">PDF</a></p>

## Reproducibility notes

- Use the dataset splits, entity and relation mappings, and filtered evaluation protocol specified in the paper.
- Construct neighborhood features, training positives, and calibration statistics from the training graph only.
- Select checkpoints using validation MRR and compare RAW and FULL on the same frozen checkpoints.
- Retain the experiment-specific configurations, random seeds, and numerical settings.
- Prepare matching external assets and configure local paths before running the scripts.

Python syntax has been checked; end-to-end training, evaluation, and numerical reproduction have not yet been verified.

## Acknowledgements and usage

The predictor builds upon PEMLM/PEMLM-F; cross-backbone experiments use SimKGC and A*Net. We thank the authors and maintainers of these implementations and benchmark datasets. Please cite the original publications and retain applicable license notices. Third-party code and datasets are subject to their respective licenses and usage conditions; redistribution permissions for the included materials have not yet been verified.
