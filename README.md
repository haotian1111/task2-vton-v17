# Task 2 Virtual Try-On: V16 vs V17

This repository contains the reproducible release for our Project 2 Task 2 bonus virtual try-on result.

The repo is intentionally focused on two versions:

- **V16 Baseline**: the previous strong multi-candidate submission.
- **V17 Safe**: the final recommended version, built by a conservative selector on top of V16 and other candidate outputs.

## Best Result

Use **V17 Safe** for submission.

| Version | VTO Score | Garment | Identity | Preserve |
|---|---:|---:|---:|---:|
| V17 Safe | 0.7345 | 0.7151 | 0.9257 | 0.6845 |
| V16 Baseline | 0.7263 | 0.7127 | 0.9260 | 0.6883 |

The score is a course-project proxy metric, not a paper-standard benchmark.

## Repository Layout

- `releases/v16_baseline/submission/`: V16 output images.
- `releases/v17_safe/submission/`: final V17 output images.
- `releases/v17_safe/compare_vs_v16.png`: visual comparison between V16 and V17.
- `releases/v17_safe/candidate_sheet.png`: V17 candidate-selection overview.
- `releases/v17_safe/evaluation/`: V16 vs V17 metric report.
- `tools/build_v17_industrial_pipeline.py`: deterministic V17 selector.
- `tools/evaluate_vton_outputs.py`: evaluation script.
- `docs/v17_reproduction.md`: reproduction and evaluation commands.

## Quick Start

Install the minimal Python dependencies:

```bash
pip install -r requirements-v17-repro.txt
```

Evaluate the included V16/V17 outputs:

```bash
python tools/evaluate_vton_outputs.py \
  --manifest manifests/taskb_zip.csv \
  --candidate-dir v16=releases/v16_baseline/submission \
  --candidate-dir v17_safe=releases/v17_safe/submission \
  --output-dir reports/v16_v17_eval \
  --report-name v16_vs_v17_safe_fast \
  --no-clip
```

## Rebuild V17

V17 is a deterministic selector over pre-generated candidate pools. To rebuild it exactly, the intermediate candidate output folders must exist under `outputs/`.

See:

```text
docs/v17_reproduction.md
```

## Notes

This repository does not include model checkpoints, training datasets, or all intermediate candidate folders. It includes the final V16/V17 outputs, selector code, evaluation code, and enough documentation for others to inspect and reproduce the final selection logic when candidate outputs are available.
