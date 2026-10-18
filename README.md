<div align="center">

# HalluDet

**Span-level hallucination detection for retrieval-augmented generation from frozen attention features**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.13](https://img.shields.io/badge/PyTorch-2.13-EE4C2C.svg)](https://pytorch.org/)
[![Dataset: RAGTruth](https://img.shields.io/badge/Dataset-RAGTruth%20QA-2E7D32.svg)](https://github.com/ParticleMedia/RAGTruth)

Code, results and run records for the study
*A Controlled Study of Architecture and Input Signal in Span-Level Hallucination Detection from Frozen Attention Features* (manuscript under review).

</div>

---

## Contents

- [Overview](#overview)
- [Highlights](#highlights)
- [Architecture](#architecture)
- [Attention features](#attention-features)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Reproducibility and provenance](#reproducibility-and-provenance)
- [Scope and limitations](#scope-and-limitations)
- [Citation](#citation)
- [Funding](#funding)
- [License](#license)

## Overview

Large language models that answer from retrieved passages still produce content that the passages do not support. HalluDet marks exactly which parts of a response are unsupported. Given the passages, the question, and a generated response, it returns the hallucinated spans as character offsets.

The detector reads the attention of a small, frozen language model, TinyLlama-1.1B-Chat, which acts as a probe. The probe is separate from the models that wrote the responses, so one trained detector serves every generator in RAGTruth, including closed models whose internals are not accessible.

Around the detector, the study asks a second question. When a detector of this kind reaches a ceiling, is it limited by the information in its input features or by the capacity of the model that reads them? The repository contains every experiment, result file and run database behind that comparison.

## Highlights

- **One detector for all generators.** A frozen 1.1B probe reads responses from six generators, two of them closed models.
- **Well-formed spans by construction.** A conditional random field (CRF) decodes BIO tags under hard transition constraints, so an inside tag never follows an outside tag.
- **Competitive token F1 with a small probe.** On the RAGTruth QA test split, token F1 is 0.5837, comparable to published attention-based detectors built on an 8B backbone.
- **Controlled comparison of model and input.** With the features fixed, a 36-cell architecture grid, five alternative encoders and retuned learning rates stayed within seed noise. With the model fixed, a better input signal moved token F1 strongly.
- **Full traceability.** Every reported number traces to a result file, and every file is hashed in `MANIFEST.json`.

## Architecture

<p align="center">
  <img src="docs/figures/architecture.png" alt="HalluDet architecture: passages, question and response pass through a frozen probe and attention-feature extraction, then two feature towers, a fusion layer, a Transformer encoder, an emission layer and a constrained CRF that outputs hallucinated spans." width="760">
</p>

<p align="center"><em>The shaded block is frozen and receives no gradients. The dashed block is trained, and its width, depth, head count and fusion type are varied in the study.</em></p>

The pipeline has five stages.

1. **Frozen probe.** TinyLlama-1.1B-Chat (22 layers, 32 heads per layer) reads the passages, the question and the response in one forward pass.
2. **Attention features.** Seven features summarize the attention at every response token and are standardized with training-split statistics.
3. **Two feature towers and fusion.** The five per-head features (3,520 dimensions) and the two cross-head features (23 dimensions) pass through separate towers, so the wide group cannot swamp the narrow one. A fusion layer joins the two streams.
4. **Transformer encoder.** A pre-layer-norm Transformer encoder with learned position embeddings adds context across the response.
5. **Constrained decoding.** A linear layer scores the B, I and O tags, and a linear-chain CRF decoded by Viterbi turns the scores into spans. The transitions O to I and start to I are blocked, so every decoded span is well formed without post-processing.

**Final configuration.** Model width 384, gated fusion, 3 encoder layers with 8 heads, dropout 0.087. The training objective combines the CRF negative log-likelihood, a focal cross-entropy, and a boundary term from two auxiliary start and end heads that are used only during training. The configuration was selected by a 50-trial Optuna search on validation (`artifacts/v10_run/v10_final_cfg.json`).

## Attention features

| Feature | Group | What it measures |
|---|---|---|
| *attn-out-norm* | Semantic, per head | How much content a head delivers to a token, as the norm of the attention-weighted value vectors after the output projection |
| *attn-entropy* | Semantic, per head | How widely a head spreads its attention over the input |
| *lookback-decay* | Semantic, per head | The share of attention on the prompt rather than on earlier response tokens, with recent positions weighted more |
| *attn-val-norm* | Semantic, per head | How much value content lies at the attended positions, regardless of direction |
| *attn-step-div* | Semantic, per head | How much a head's attention distribution changes from one token to the next (Jensen-Shannon divergence) |
| *attn-head-div* | Structural, per layer | How differently the heads of one layer attend at the same token |
| *rollout-influence* | Structural, per token | How much later positions draw on a token when attention is traced through every layer |

The code and the result files keep the feature identifiers of the recorded run, so that every file still matches its hash in `MANIFEST.json`. The correspondence is:

| Identifier in code and results | Name in the paper |
|---|---|
| `key_avg` | *attn-out-norm* |
| `query_entropy` | *attn-entropy* |
| `infoflow_norm` | *attn-val-norm* |
| `lookback_distweighted` | *lookback-decay* |
| `attention_drift` | *attn-step-div* |
| `head_disagreement_jsd` | *attn-head-div* |
| `hcs_rollout` | *rollout-influence* |

## Results

### Held-out test split

RAGTruth question-answering test split, 900 responses. The final model was evaluated once, after its configuration was frozen on validation.

| Token level | | Span level | | Probabilities | |
|---|---|---|---|---|---|
| Precision | 0.5789 | Exact F1 | 0.1846 | AUROC | 0.9128 |
| Recall | 0.5886 | Relaxed F1 | 0.4176 | Average precision | 0.5632 |
| F1 | 0.5837 | Boundary F1 (±1 token) | 0.2330 | Expected calibration error | 0.0297 |
| | | Fragmentation | 0.9956 | Brier score | 0.0407 |

Bootstrap 95 percent intervals over the responses are 0.5162 to 0.6439 for token F1 and 0.1343 to 0.2364 for exact span F1. Source: `artifacts/v10_run/v10_experiment_summary.json`.

### Comparison with published detectors

Token-level results on the same test split, in percent. Prior rows are quoted from publication.

| System | Backbone | Precision | Recall | F1 |
|---|---|---|---|---|
| *Backbone fine-tuned end to end* | | | | |
| Fine-tuned LLM (Ogasa and Arase, 2025) | Llama-3-8B-Instruct | 62.8 | 56.9 | 59.7 |
| *Frozen backbone, attention features only* | | | | |
| Lookback Lens, as reimplemented by Ogasa and Arase | Llama-3-8B-Instruct | 53.5 | 7.6 | 13.2 |
| Multi-view, raw (Ogasa and Arase, 2025) | Llama-3-8B-Instruct | 47.7 | 68.7 | 56.3 |
| Multi-view, norm (Ogasa and Arase, 2025) | Llama-3-8B-Instruct | 57.4 | 54.0 | 55.6 |
| **HalluDet** | **TinyLlama-1.1B** | **57.9** | **58.9** | **58.4** |

The comparison is not controlled. The systems use different tokenizers, slightly different training and validation splits, and their own search budgets, and the bootstrap interval of HalluDet overlaps the published multi-view and fine-tuned scores. The table supports one reading: a probe roughly seven times smaller reaches token F1 comparable to these 8B-backbone detectors.

### Architecture against input signal

<p align="center">
  <img src="docs/figures/signal_vs_architecture.png" alt="Two panels. Panel (a): validation token F1 for the architecture grid and five alternative encoders all falls inside the seed-noise band, while linear capacity anchors fall below it. Panel (b): token F1 rises from about 0.64 to about 0.86 as the AUROC of a synthetic input channel increases to 0.78." width="640">
</p>

<p align="center"><em>(a) Model varied with the input fixed. (b) Input varied with the model fixed, using a synthetic channel built from gold labels.</em></p>

- **Model varied, features fixed.** Across the 36-cell architecture grid, five alternative sequence encoders (from a position-wise MLP to a Transformer with more than four times the parameters) and retuned learning rates, validation token F1 stayed within the spread between random seeds (seed SD 0.0083). This is an absence of separable architecture effects, not a demonstrated equivalence: the equivalence test was inconclusive at three seeds per configuration.
- **Input varied, model fixed.** A synthetic input channel at the quality of the best real feature column (AUROC 0.78) raised token F1 by 0.2279. The channel is built from gold labels. It is an experimental instrument that measures headroom, not a detector, and the 0.78 level was run with two seeds.
- **Controls.** A random 2 percent of the semantic feature columns matched the full input. Models trained on permuted labels or noise features scored near zero. More training data brought no material token-level gain.
- **Capacity anchors.** A per-token linear readout reached 0.5380 validation token F1, adding the constrained CRF raised it to 0.6101, and the full two-tower model reached 0.6366.
- **Span quality behaves differently.** It depends mainly on the tag scheme and the decoder. Replacing BIO supervision with binary tagging lowered token F1 modestly but nearly eliminated exact span matches.
- **What token F1 rewards.** When token positions are scrambled within each response, about 54 percent of the above-floor token score survives. Token F1 partly rewards detecting that a response contains a hallucination rather than locating it, so span criteria matter for localization.

### Calibration

<p align="center">
  <img src="docs/figures/calibration_test.png" alt="Two panels. Panel (a): reliability diagram over fifteen bins, where high predicted probabilities overstate the observed share of hallucinated tokens. Panel (b): histograms of predicted probabilities by gold label on a log scale, with most tokens predicted near zero." width="700">
</p>

<p align="center"><em>(a) Reliability over fifteen equal-width bins. (b) Predicted probabilities by gold label.</em></p>

Calibration error over all tokens is small (0.0297), because most tokens are correctly predicted near zero. For hallucinated tokens alone it is 0.3846: high predicted probabilities overstate how often a token is actually hallucinated. Token probabilities are the CRF forward-backward marginals, P(B) + P(I).

## Repository structure

```
halludet/
├── notebooks/
│   ├── 01-qa-dataset-creation.ipynb              RAGTruth QA to three span-annotated splits
│   ├── 02-qa-attention-feature-extraction.ipynb  frozen probe to seven token-aligned feature tensors
│   └── 03-halludet-v10-two-tower-fusion.ipynb    search, architecture grid, controls, test evaluation, figures
├── artifacts/v10_run/
│   ├── v10_*.json, *_summary.json                every result file the run wrote
│   ├── *.db                                      run records: Optuna study, architecture grid, ablation,
│   │                                             controlled arms, capacity anchors, replicate seeds
│   └── fig_*, Results-*                          figures drawn by notebook 03
├── features/                                     feature registry, tower layout, extraction diagnostics
├── data/
│   ├── processed/                                split definitions and statistics
│   └── raw/                                      place the RAGTruth files here (not included)
├── docs/figures/                                 figures used in this README
├── MANIFEST.json                                 SHA-256 of every file in the original run package
├── requirements.txt                              exact environment of the run
└── LICENSE
```

The notebooks are stored with their outputs from the recorded run.

## Getting started

### Requirements

The run used Python 3.12.10, PyTorch 2.13.0 with CUDA 13.2, and Transformers 5.15.0.

```bash
git clone https://github.com/AongCho880/halludet.git
cd halludet
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

Feature extraction needs one GPU. All runs used a laptop with an NVIDIA GeForce RTX 5060 Laptop GPU (8 GB), an Intel Core Ultra 7 255HX and 32 GB of RAM.

### Data and model

| Item | How to obtain it |
|---|---|
| RAGTruth corpus (`response.jsonl`, `source_info.jsonl`) | Download from the [RAGTruth repository](https://github.com/ParticleMedia/RAGTruth) into `data/raw/`. Its own license applies. |
| Processed splits and tokenized files | Rebuilt by notebooks 01 and 02. |
| Extracted feature tensors (about 7.1 GB) | Rebuilt by notebook 02. |
| Final model `halludet_v10_best.pt` (285 MB) | Download from the [Releases](../../releases) page and place it in `artifacts/v10_run/`. |

### Running the pipeline

1. Set `LOCAL_ROOT` in the first cell of each notebook to the root of this repository. Notebook 03 also reads the environment variable `HALLUDET_ROOT`.
2. **Notebook 01** (CPU, minutes) builds the training, validation and test splits: 4,405, 487 and 900 responses.
3. **Notebook 02** (one GPU) extracts the seven features. Probe `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, seed 42, sequence cap 1,024 tokens.
4. **Notebook 03** runs the search, the architecture grid, the controlled arms and the single test evaluation. Long stages resume from the databases in `artifacts/v10_run/`, so the recorded results are reused rather than retrained. Delete a database to recompute that stage.

## Reproducibility and provenance

- **Hashes.** `MANIFEST.json` lists the SHA-256 of every file in the complete run package, including the files that are not stored here, so a rebuilt file can be checked against the original. The final checkpoint has SHA-256 `b6d583ba33933638c9890f4b013290a2a131b41badf9ea7134754d8a795aa274`. One file differs from the manifest by design: `requirements.txt` was converted from UTF-16 to UTF-8, with its contents unchanged.
- **Feature-set guard.** Notebook 03 recomputes the feature-set hash (`2ba99582787a`) from its configuration and refuses to load a checkpoint that disagrees, so a changed feature set cannot be used silently.
- **Test discipline.** Every choice was made on validation. The test split was read once, after the configuration was frozen.
- **Pre-registered criteria.** `artifacts/v10_run/v10_claim_report.json` records the verdict for each pre-registered criterion and hashes every file the verdict rests on.
- **Split hygiene.** `artifacts/v10_run/v10_split_overlap_audit.json` confirms that no record or source passage is shared between splits.

## Scope and limitations

- The study uses one probe, one feature family and one corpus (RAGTruth QA), with lightweight sequence encoders and structured decoders. Its conclusions are scoped to that family of detectors.
- The architecture result is an absence of separable effects at three seeds per configuration, not a proof of equivalence.
- The synthetic input channel is built from gold labels and serves only to measure headroom. It was run with two seeds at its verdict level.
- Leave-one-out feature ablation was a null result: no single feature removal separated from seed noise, which is consistent with redundancy among the features.

## Citation

The manuscript is under review. Citation details will be added on publication.

## Funding

This work was supported by the sub-project "BDAI: Leveraging BanglaDesh Sectoral Knowledge Graphs and Large Language Models for Artificial Intelligence-Driven Insights" (PIN 13211) of the Higher Education Acceleration and Transformation (HEAT) project of the University Grants Commission of Bangladesh, financed by the World Bank. The work was carried out at the Department of Computer Science and Engineering, University of Chittagong.

## License

The code in this repository is released under the [MIT License](LICENSE). The RAGTruth corpus and the TinyLlama model are distributed by their authors under their own licenses.

Questions and issues are welcome through the [issue tracker](../../issues).
