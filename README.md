# Calibrated Zero-Shot NLP Pipeline for Code-Mixed Roman Urdu

Replication package for:

**From Label-Only Benchmarks to Temporal Signals: A Calibrated, Explainable
Zero-Shot NLP Pipeline for Code-Mixed Roman Urdu**

S. M. W. Shah, H. Arshad, M. I. Mohmand (corresponding), U. M. D. Chaudhary

---

## What is and is not included

**Raw comment texts are not redistributed**, in line with platform terms of
service and the ethical position stated in the manuscript (Sections 3.1, 3.5).
No comment identifiers, author names, channel names or video identifiers appear
in any released file.

The corpus is reproducible from the released collection scripts and the complete
232-query two-wave protocol. All aggregate matrices needed to reproduce every
result from the weekly-signal stage onward are included.

---

## Contents

### `code/`

| File | Purpose |
|---|---|
| `collect_youtube_comments.py` | Wave-1 collector (yt-dlp discovery + API comments) |
| `collect_youtube_comments_v5.py` | Wave-2 collector (232 queries, incremental/resumable) |
| `pipeline.py` | Stages 1–4: RUHSOLD classifiers → corpus scoring → weekly matrix → rolling-origin experiments → bootstrap inference |
| `diagnose_coverage.py` | Pre-flight check: confirms wave 1 and wave 2 cover comparable weeks, ruling out temporal coverage as a confound |
| `exp2.py` | Scale-matched sampling experiment (Section 4.10): three week-stratified arms at matched n = 4,000, five draws each, fixed random-forest estimator |
| `figures.py` | Regenerates manuscript figures at 600 dpi |
| `xlmr_baseline_colab.ipynb` | XLM-RoBERTa baseline (Colab, free GPU) |

### `data/`

| File | Contents |
|---|---|
| `weekly_matrix.csv` | 208-week aggregated signal and target matrix. Primary reproducibility artifact — all Section 4 results follow from it |
| `corpus_index.csv` | Text-free corpus index (12,003 rows): `row_index`, `doc_key` (salted hash, nothing recoverable), `week`, `wave` (wave_1 n=5,560 / wave_2 n=6,443), `like_count` |
| `youtube_search_queries_232.xlsx` | Full two-wave query protocol with wave, query type and target period |
| `stage1_results.json` | Layer-1 RUHSOLD classifier results (Section 4.1) |
| `subsample_results_v2.json` | Scale-matched sampling experiment results with per-model robustness across four estimators |

### `figures/`

All nine manuscript figures at 600 dpi, RGB, PNG. Regenerate with `figures.py`.

| File | Manuscript | Content |
|---|---|---|
| `fig01_methodological_pipeline.png` | Figure 1 | Five-phase workflow |
| `fig02_classifier_performance.png` | Figure 2 | Layer-1 classifier macro-F1 |
| `fig03_timeline.png` | Figure 3 | Weekly ACLED activity, corpus volume, hostility |
| `fig04_roc_pr_curves.png` | Figure 4 | ROC and precision–recall, h = 1 |
| `fig05_horizon_profile.png` | Figure 5 | AUC-ROC across h = 1–4 |
| `fig06_ablation.png` | Figure 6 | Feature-family ablation |
| `fig07_tracking.png` | Figure 7 | Out-of-sample tracking vs. persistence |
| `fig08_calibration.png` | Figure 8 | Reliability diagrams, before and after isotonic calibration |
| `fig09_temporal_shap.png` | Figure 9 | Temporal SHAP family attribution |


---

## External data (obtain directly, not redistributed)

**RUHSOLD benchmark and lexicon**
```bash
git clone https://github.com/haroonshakeel/roman_urdu_hate_speech ruhsold
```

**ACLED Pakistan 2021–2024** — from [acleddata.com](https://acleddata.com) (free
registration). Export Pakistan, 2021-01-01 to 2024-12-31, all event types. Save
as `pakistan_2021_2024.csv` beside `pipeline.py`.

---

## Reproduction

Results from the weekly-signal stage onward (Sections 4.3–4.10) reproduce
directly from `weekly_matrix.csv` without re-collection:

```bash
pip install -r requirements.txt
python pipeline.py          # rolling-origin experiments, ~10 min CPU
python figures.py
```

Layer-1 classifier results (Section 4.1) additionally require the RUHSOLD clone.

### Scale-matched sampling experiment (Section 4.10)

The wave-1 versus full-corpus contrast in Section 4.6 confounds sampling
strategy with corpus scale. `exp2.py` resolves this by comparing at matched
n = 4,000 with a fixed estimator and five draws per arm:

```bash
python -c "import pipeline; pipeline.stage1()"   # produces classifiers.joblib
python diagnose_coverage.py                      # confirms coverage is not a confound
python exp2.py                                   # writes subsample_results_v2.json
```

Both scripts require a local copy of the corpus with text, which is not
redistributed here. The ACLED-only comparator uses no corpus-derived features and
must return an identical value across every arm and seed; `exp2.py` reports this
spread as a correctness check on the harness.

### Full corpus re-collection (optional)

Requires a free YouTube Data API v3 key:

```bash
python collect_youtube_comments.py       # wave 1
python collect_youtube_comments_v5.py    # wave 2, resumes from wave-1 state
```

Re-collection will not reproduce the corpus exactly: comments deleted or edited
since collection are irrecoverable, and API result ordering is not guaranteed
stable. Expect close but not identical corpus statistics. This is inherent to
platform-sourced data and is why the aggregate matrices are released.

---

## Method notes

- Evaluation is expanding-window rolling-origin (init 104 weeks, step 8), giving
  103 out-of-sample weeks.
- Warning thresholds are recomputed inside each training window only; there is no
  leakage from test periods.
- Models are refit independently at each horizon h ∈ {1, 2, 3, 4}.
- Wave contrast (Table 6): filter `corpus_index.csv` on `wave == 'wave_1'` versus
  the full index, and run the pipeline with identical settings on each.
- Calibration (Section 4.8) uses post-hoc isotonic regression fitted on the last
  20% of each expanding training window.

---

## Ethics

All source data are public. The pipeline operates on aggregate weekly signals and
is unsuitable for individual-level surveillance, profiling, or enforcement.
Comment identifiers and author information are discarded after feature extraction
and appear in no released file.

---

## License

Code: MIT. Data files: CC BY 4.0. Raw comment texts are not included and are not
redistributed.
