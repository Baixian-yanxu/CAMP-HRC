CAMP-HRC
Knowledge Graph Completion with Hierarchical Relation-Conditioned Calibration
Cardinality-aware modulation · Multi-positive learning · Hierarchical score calibration
Overview · Datasets · Installation · Training · Results · Reproducibility
---
> **TL;DR:** CAMP learns semantic–structural query representations with multi-positive supervision. HRC refines candidate rankings using training-graph statistics without retraining the backbone.
Overview
CAMP-HRC combines Cardinality-Aware Modulation and Multi-Positive Learning (CAMP) with Hierarchical Relation-Conditioned Calibration (HRC) for knowledge graph completion on WN18RR, FB15k-237, NELL23K, and NELL995.
<p align="center">
  <img src="figures/Figure2.png" width="100%" alt="CAMP-HRC framework">
</p>
<p align="center">
  <em>Overall architecture of CAMP-HRC.</em><br>
  <a href="figures/Figure2.pdf">View the original PDF</a>
</p>
Framework components
Component	Role
Relation-conditioned fusion	Modulates semantic and structural representations using directed relation types and query-specific counts.
Query neighborhood context (QNC)	Refines the head representation with training-graph neighborhood information.
BERT-based predictor	Produces full-entity scores with a candidate-semantic residual.
Multi-positive learning (MP)	Supervises all distinct known tails of eligible training queries alongside current-tail classification.
HRC	Calibrates candidate scores after freezing the trained backbone.
Hierarchical calibration
<p align="center">
  <img src="figures/Figure1.png" width="90%" alt="Motivation for HRC">
</p>
<p align="center">
  <em>Motivation for cross-relation and directed-role calibration.</em><br>
  <a href="figures/Figure1.pdf">View the original PDF</a>
</p>
Stage	Calibration evidence	Scope
Prior	Tail frequency	Across four frequency bins
Joint	Cross-relation incidence counts	Within each frequency bin
Role	Directed relation roles	Within each joint cell
Tail-frequency bins: `0`, `1`, `2–3`, `≥4`.  
Cross-relation incidence bins: `0`, `1–2`, `3–9`, `≥10`.
<p align="center">
  <img src="figures/Figure3.png" width="90%" alt="Three hierarchical calibration stages">
</p>
<p align="center">
  <em>Probability adjustment at three nested scales.</em><br>
  <a href="figures/Figure3.pdf">View the original PDF</a>
</p>
The final candidate score follows the three-stage adjustment in Section 3.4:
$$
\ell_t^{\mathrm{FULL}}=\ell_t^{\mathrm{FP}}+\delta_{r,t}
-\log\frac{\sum_{u\in C(t)}p_u^{\mathrm{FP}}e^{\delta_{r,u}}}
{\sum_{u\in C(t)}p_u^{\mathrm{FP}}}.
$$
HRC operates on enabled directed one-to-many relations. The joint and role stages preserve bin and cell probability mass, respectively, under the numerical conditions in the paper. Other directions retain RAW scores.
---
Repository organization
Path	Description
`camp/wn18rr/`	WN18RR backbone, training and calibration
`camp/fb15k237/`	FB15k-237 implementation
`camp/nell23k/`	NELL23K implementation
`camp/nell995/`	NELL995 implementation
`camp/variants/`	MP controls and low-resource source overlays
`camp/backbones/`	SimKGC and A*Net transfer implementations
`configs/`	Experimental configurations
`scripts/`	Main training launchers
`tools/`	Variant preparation, ranking analysis and efficiency benchmarks
`figures/`	Manuscript figures and PNG previews
`environment.yml`	Core environment specification
Core HRC routines are implemented in `cardinality_calibration.py` and `typed_role.py`, with general-dataset counterparts where applicable.
---
Datasets
Dataset	Data directory	Evaluation split
WN18RR	`camp/wn18rr/backbone/data/WN18RR/`	PEMLM filtered split
FB15k-237	`camp/fb15k237/backbone/data/FB15k-237/`	Filtered test split
NELL23K	`camp/nell23k/backbone/data/NELL23K/`	Original test triples
NELL995	`camp/nell995/backbone/data/NELL995/`	Original test file
Use the original entity and relation mappings and the evaluation protocol in Section 4.1.1. Training positives, neighborhood features and HRC statistics must use training triples only.
---
Installation
```bash
git clone https://github.com/Baixian-yanxu/CAMP-HRC.git
cd CAMP-HRC

conda env create -f environment.yml
conda activate camp-hrc
```
Verify GPU availability:
```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```
The environment is not version-locked or end-to-end tested. Check CUDA, PyTorch and Transformers compatibility. A*Net requires its separate dependencies.
External assets
Large pretrained weights and trained checkpoints are not included.
Dataset / component	Required resource
WN18RR	`bert-base-uncased/pytorch_model.bin` and `WN18RR_word_embeddings.pt`
FB15k-237	`FB15k237_word_embeddings_SAFE61.pt` and matching tokenizer/foundation assets
NELL23K / NELL995	Matching `word_embeddings.pt` and frozen BERT foundation
WN18RR resource paths and hashes: `EXTERNAL_ASSET_SHA256.json`.
FB15k-237: follow its original source configuration.
NELL datasets: place embeddings under `camp/<dataset>/backbone/model/<dataset>/`; `pilot_prepare.py` provides preprocessing logic requiring the original inputs and foundation.
Obtain the exact matching assets before training. A complete download or regeneration procedure for all external resources is not yet provided.
---
Training
Run the following example commands from the repository root after preparing the required assets and local paths.
WN18RR
```bash
bash scripts/train_wn18rr.sh 59 /absolute/path/to/output
```
FB15k-237
```bash
bash scripts/train_fb15k237.sh 42 /absolute/path/to/output
```
NELL23K and NELL995
```bash
bash scripts/train_nell23k.sh 57
bash scripts/train_nell995.sh 57
```
Each command launches one run. Use the experiment-specific seeds and configurations for multi-run comparisons.
---
Main experiment configurations
Dataset	Epochs	Training batch	Validation batch
WN18RR	50	512	128
FB15k-237	50	512	256
NELL23K	80	512	64
NELL995	50	256	32
<details>
<summary><b>Shared hyperparameters (Table 2)</b></summary>
Hyperparameter	Value
Optimizer	Adam
Embedding dimension	768
ComplEx learning rate	0.001
Other learning rate	0.00003
Structural negatives	2048
Label-smoothing coefficient	0.9
Structural loss weight	2.0

MP target weight	0.015
Gate penalty weight	0.00005
</details>
Evaluation protocol
Setting	Protocol
Checkpoint selection	Highest validation MRR before calibration
Prediction	Filtered head and tail prediction via inverse relations
RAW / FULL comparison	Identical frozen checkpoints and test queries
Main benchmarks	Five runs per dataset
HRC scoring ablation	15 shared WN18RR checkpoints
Evaluation and transfer drivers require matching checkpoints and local path configuration. Use the ranking and tie conventions in the paper.
---
Results
Main benchmark summary
Results from Tables 3 and 4 of the manuscript, averaged over five runs per dataset. Bold indicates improvement over the paired RAW result.
Dataset	Scoring	MRR ↑	Hits@1 ↑	Hits@3 ↑	Hits@10 ↑
WN18RR	RAW	0.548	0.502	0.564	0.637
	FULL	0.588	0.536	0.608	0.693
FB15k-237	RAW	0.334	0.242	0.366	0.514
	FULL	0.350	0.257	0.386	0.537
NELL23K	RAW	0.227	—	—	0.379
	FULL	0.239	—	—	0.396
NELL995	RAW	0.528	—	—	0.640
	FULL	0.541	—	—	0.653
<p align="center">
  <img src="figures/Figure4.png" width="90%" alt="Main benchmark results">
</p>
<p align="center"><a href="figures/Figure4.pdf">View the original PDF</a></p>
---
Ablation studies
HRC scoring variants
Nine scoring variants evaluated on the same 15 frozen WN18RR checkpoints (Table 5). See `camp/wn18rr/` and `tools/relation_analysis/`.
<p align="center">
  <img src="figures/Figure5.png" width="90%" alt="HRC scoring ablation">
</p>
<p align="center"><a href="figures/Figure5.pdf">View the original PDF</a></p>
Multi-positive training controls
Variant	Supervision
`MP_FULL`	Full multi-positive objective
`MP_OFF`	Multi-positive objective disabled
`MP_CURRENT_LABEL`	Auxiliary current-label control
Example: reconstruct a source variant.
```bash
python tools/prepare_variant.py mp/MP_OFF /absolute/path/to/variant
```
Prepare matching assets and use the training entry point in the reconstructed directory.
---
Relation-wise calibration analysis
Query-level rank changes on WN18RR across directed relation types.
<p align="center">
  <img src="figures/Figure6.png" width="90%" alt="Relation-wise calibration">
</p>
<p align="center"><a href="figures/Figure6.pdf">View the original PDF</a></p>
Rank capture and significance analysis: `tools/relation_analysis/`. Generate the ranks from the matching checkpoints; precomputed ranks are not distributed.
---
Low-resource experiments
Training coverage: 20%, 40%, 60%, 80%, 100%.
<p align="center">
  <img src="figures/Figure7.png" width="90%" alt="Low-resource experiments">
</p>
<p align="center"><a href="figures/Figure7.pdf">View the original PDF</a></p>
```bash
python tools/prepare_variant.py low_resource/LR20 /absolute/path/to/variant
```
Use `LR40`, `LR60` or `LR80` for the other subsets. The full-resource implementation is in `camp/wn18rr/`.
---
Computational efficiency
HRC overhead for scoring and filtered ranking of 5,648 validation queries on an RTX 4090:
Additional cost	Value
Runtime	0.143 s
Peak allocated GPU memory	0.084 GiB
Benchmark implementation: `tools/efficiency/`.
---
Cross-backbone transfer
HRC is applied to frozen SimKGC and A*Net backbones on WN18RR (Table 10).
Backbone	Scoring	MRR (mean ± SD) ↑	Hits@1 ↑	Hits@3 ↑	Hits@10 ↑	MR ↓
SimKGC	RAW	0.633 ± 0.019	0.534	0.701	0.806	133.420
	FULL	0.650 ± 0.019	0.550	0.720	0.823	96.194
SimKGC	GRAPH	0.638 ± 0.018	0.540	0.705	0.809	112.233
	GRAPH + FULL	0.656 ± 0.017	0.557	0.724	0.826	82.935
A*Net	RAW	0.581 ± 0.004	0.521	0.611	0.700	2020.048
	FULL	0.584 ± 0.004	0.524	0.613	0.701	1290.529
GRAPH denotes SimKGC graph reranking. GRAPH + FULL applies HRC after reranking.
<p align="center">
  <img src="figures/Figure8.png" width="90%" alt="Cross-backbone transfer">
</p>
<p align="center"><a href="figures/Figure8.pdf">View the original PDF</a></p>
Transfer implementations: `camp/backbones/`.
---
Reproducibility notes
Retain the original data splits, mappings and filtered evaluation protocol.
Use training-only statistics for HRC and neighborhood construction.
Compare RAW and FULL on the same frozen checkpoints.
Preserve experiment-specific configurations, seeds and numerical settings.
Prepare external assets and configure local paths before running the scripts.
End-to-end numerical reproduction with the distributed code and environment has not yet been verified.
Acknowledgements and usage
CAMP builds upon PEMLM/PEMLM-F; transfer experiments use SimKGC and A*Net. We acknowledge their authors and the benchmark dataset maintainers.
Third-party code and datasets remain subject to their respective licenses and usage conditions. Redistribution permissions for the included third-party materials have not yet been verified. Retain applicable notices and cite the original sources.
