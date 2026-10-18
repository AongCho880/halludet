# HalluDet

Code, results and run records for the study **"A Controlled Study of Architecture and Input Signal in Span-Level Hallucination Detection from Frozen Attention Features"** (manuscript under review).

HalluDet detects hallucinated spans in retrieval-augmented question answering. It reads seven attention features from a frozen TinyLlama-1.1B-Chat probe, encodes them in two towers joined by a fusion layer, adds context with a Transformer encoder, and decodes BIO tags with a conditional random field under hard transition constraints. The probe is separate from the models that wrote the responses, so one trained detector serves all six generators in RAGTruth, including closed models.

Around the detector, the study tests whether token-level detection is limited by the input features or by the model that reads them.

## Repository contents

```
notebooks/
  01-qa-dataset-creation.ipynb             RAGTruth QA  ->  three span-annotated splits
  02-qa-attention-feature-extraction.ipynb frozen probe  ->  seven token-aligned feature tensors
  03-halludet-v10-two-tower-fusion.ipynb   search, architecture grid, controls, test evaluation, figures
artifacts/v10_run/
  v10_*.json, *_summary.json               every result file the run wrote
  *.db                                     run records (Optuna study, architecture grid, ablation,
                                           controlled arms, capacity anchors, replicate seeds)
  fig_*, Results-*                         figures drawn by notebook 03
features/
  feature_schema.json                      feature registry, tower layout, probe provenance, digests
  feature_*.json, effective_dimensionality.json   extraction diagnostics
data/processed/
  dataset_manifest.json, split_card_*.json split definitions and statistics
data/raw/                                  place the RAGTruth files here (not included)
MANIFEST.json                              SHA-256 of every file in the original run package
requirements.txt                           the exact environment of the run
```

The notebooks are stored with their outputs from the recorded run.

### Not included in the repository

| Item | How to obtain it |
|---|---|
| RAGTruth corpus (`response.jsonl`, `source_info.jsonl`) | Download from the [RAGTruth repository](https://github.com/ParticleMedia/RAGTruth) into `data/raw/`. Its own license applies. |
| Processed splits and tokenized files | Rebuilt by notebook 01 and notebook 02 from the RAGTruth files. |
| Extracted feature tensors (about 7.1 GB) | Rebuilt by notebook 02 (one GPU). |
| Final model `halludet_v10_best.pt` (285 MB) | Attached to the GitHub release of this repository. Place it in `artifacts/v10_run/`. |

`MANIFEST.json` lists the hashes of the complete run package, including the files above, so a rebuilt file can be checked against the original. The final checkpoint has SHA-256 `b6d583ba33933638c9890f4b013290a2a131b41badf9ea7134754d8a795aa274`. One file differs from the manifest by design: `requirements.txt` was converted from UTF-16 to UTF-8 so that it displays and installs everywhere. Its contents are unchanged.

## Feature names

The paper uses descriptive feature names. The code and the result files keep the identifiers of the recorded run, so that every file still matches its hash in `MANIFEST.json`.

| Identifier in code and results | Name in the paper |
|---|---|
| `key_avg` | *attn-out-norm* |
| `query_entropy` | *attn-entropy* |
| `infoflow_norm` | *attn-val-norm* |
| `lookback_distweighted` | *lookback-decay* |
| `attention_drift` | *attn-step-div* |
| `head_disagreement_jsd` | *attn-head-div* |
| `hcs_rollout` | *rollout-influence* |

## Reproducing the results

1. Create the environment. The run used Python 3.12.10, PyTorch 2.13.0 (CUDA 13.2) and Transformers 5.15.0.
   ```
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
   ```
2. Download the RAGTruth files into `data/raw/`.
3. Set `LOCAL_ROOT` in the first cell of each notebook to the root of this repository. Notebook 03 also reads the environment variable `HALLUDET_ROOT`.
4. Run notebook 01 (CPU, minutes) to build the three splits.
5. Run notebook 02 (one GPU) to extract the features. Probe: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, seed 42, 22 layers with 32 heads each, sequence cap 1024.
6. Run notebook 03. Long stages resume from the databases in `artifacts/v10_run/`, so the recorded results are reused rather than retrained. Delete a database to recompute that stage.

All runs used one laptop with an NVIDIA GeForce RTX 5060 Laptop GPU (8 GB), an Intel Core Ultra 7 255HX and 32 GB of RAM.

Notebook 03 recomputes the feature-set hash (`2ba99582787a`) from its configuration and refuses to load a checkpoint that disagrees, so a changed feature set cannot be used silently.

## Main results

Held-out RAGTruth question-answering test split (900 responses), final model, Viterbi decoding. The test split was read once, after the configuration was frozen.

| Metric | Value |
|---|---|
| Token precision / recall / F1 | 0.5789 / 0.5886 / 0.5837 |
| Exact span F1 | 0.1846 |
| Relaxed span F1 | 0.4176 |
| Expected calibration error | 0.0297 |
| Brier score | 0.0407 |

The source for these values is `artifacts/v10_run/v10_experiment_summary.json`.

What the controlled comparison shows, in the wording of the paper:

- With the features fixed, an architecture grid, five alternative encoders and retuned learning rates kept token F1 within the spread between random seeds. This is an absence of separable architecture effects, not a demonstrated equivalence. The equivalence test was inconclusive at three seeds per configuration.
- With the model fixed, a synthetic input channel built from gold labels raised token F1 well beyond that spread. This channel is an experimental instrument, not a detector.
- Span quality depends mainly on the tag scheme and the decoder. Replacing BIO supervision with binary tagging nearly eliminated exact span matches.

These findings are scoped to lightweight sequence encoders with structured decoders over frozen attention features. `artifacts/v10_run/v10_claim_report.json` records the verdict for each pre-registered criterion and hashes every file the verdict rests on.

## Citation

The manuscript is under review. Citation details will be added on publication.

## Funding

This work was supported by the sub-project "BDAI: Leveraging BanglaDesh Sectoral Knowledge Graphs and Large Language Models for Artificial Intelligence-Driven Insights" (PIN 13211) of the Higher Education Acceleration and Transformation (HEAT) project of the University Grants Commission of Bangladesh, financed by the World Bank.

## License

The code in this repository is released under the [MIT License](LICENSE). The RAGTruth corpus and the TinyLlama model are distributed by their authors under their own licenses.
