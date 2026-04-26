# VTON Evaluation Report

- Manifest: `D:\project\DL\manifests\taskb_zip.csv`
- Evaluated models: 2
- Missing outputs: 0

## Summary

| Rank | Model | Count | VTO Score | Garment | Identity | Preserve | Upper Edit SSIM | GT SSIM | GT PSNR |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | v17_safe | 16 | 0.7345 | 0.7151 | 0.9257 | 0.6845 | 0.7088 | nan | nan |
| 2 | v16 | 16 | 0.7263 | 0.7127 | 0.9260 | 0.6883 | 0.7339 | nan | nan |

## Interpretation

- `VTO Score` is a weighted project score, not a paper-standard metric.
- Paired VITON-HD scores include `GT SSIM/PSNR`, but these can reward unchanged images because the source person already wears the target garment.
- Unpaired/shuffled scores rely more on garment similarity, person preservation, and visible-edit checks.
- `Upper Edit SSIM` close to 1.0 means the upper body barely changed; that is good for paired reconstruction but suspicious for unpaired try-on.
