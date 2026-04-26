# V16/V17 Reproduction

This project release is centered on two versions:

- **V16 Baseline**: `releases/v16_baseline/submission/`
- **V17 Safe**: `releases/v17_safe/submission/`

V17 Safe is the recommended final result.

## Included Outputs

The repository includes both final output folders:

```text
releases/
  v16_baseline/
    submission/
  v17_safe/
    submission/
    compare_vs_v16.png
    candidate_sheet.png
    evaluation/
```

The release folders are meant to make the result easy to inspect without downloading model checkpoints.

## Evaluate V16 vs V17

From the repository root:

```bash
pip install -r requirements-v17-repro.txt

python tools/evaluate_vton_outputs.py \
  --manifest manifests/taskb_zip.csv \
  --candidate-dir v16=releases/v16_baseline/submission \
  --candidate-dir v17_safe=releases/v17_safe/submission \
  --output-dir reports/v16_v17_eval \
  --report-name v16_vs_v17_safe_fast \
  --no-clip
```

Expected summary:

| Version | Count | VTO Score | Garment | Identity | Preserve |
|---|---:|---:|---:|---:|---:|
| V17 Safe | 16 | 0.7345 | 0.7151 | 0.9257 | 0.6845 |
| V16 Baseline | 16 | 0.7263 | 0.7127 | 0.9260 | 0.6883 |

The metric is a fast project proxy. It is useful for comparing our own versions, but it is not a paper-standard VTO benchmark.

## Rebuild V17 From Candidate Pools

V17 Safe is not a new diffusion model. It is a deterministic selector over pre-generated candidate images.

To rebuild V17 exactly, the following candidate output folders must exist under `outputs/`:

```text
outputs/bonus_safe_challenger_v16_flux_multiseed_submission
outputs/flux2_klein_tryon_taskb_full
outputs/flux2_klein_tryon_taskb_full_seed2
outputs/fashn_vton15_taskb
outputs/fashn_vton15_taskb_s20
outputs/fashn_vton15_taskb_t50
outputs/fashn_person_taskb_full_multiseed_submission
outputs/idm_vton_taskb_zip_final_submission
outputs/idm_vton_taskb_zip_multiseed_submission
```

Then run:

```bash
python tools/build_v17_industrial_pipeline.py \
  --manifest manifests/taskb_zip.csv \
  --base-dir outputs/bonus_safe_challenger_v16_flux_multiseed_submission \
  --output-dir outputs/bonus_industrial_v17_safe_submission \
  --report-path outputs/bonus_industrial_v17_safe_submission/_v17_industrial_report.json \
  --compare-sheet outputs/bonus_industrial_v17_safe_submission_compare_vs_v16.png \
  --candidate-sheet outputs/bonus_industrial_v17_safe_submission_candidate_sheet.png \
  --replace-margin 0.060 \
  --repair-margin 0.030 \
  --patch-margin 0.090 \
  --facefix-margin 0.110 \
  --polish-margin 0.025 \
  --zip-output
```

## Why V17 Safe

V17 Safe keeps V16 as the protected baseline and only replaces an image when a candidate passes conservative safety checks. This avoids many visually risky changes while improving the average proxy score.

The final selected outputs are already included in `releases/v17_safe/submission/`.
