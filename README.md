# Task 2 Virtual Try-On Project

## Current Recommended Result

The best current submission candidate is **V17 Safe**, a deterministic multi-candidate selector over V16/FASHN/IDM/FLUX outputs with conservative safety gates.

- Reproduction notes: [docs/v17_reproduction.md](docs/v17_reproduction.md)
- GitHub-ready result release: [releases/v17_safe](releases/v17_safe)
- Final images: [releases/v17_safe/submission](releases/v17_safe/submission)
- Comparison sheet: [releases/v17_safe/compare_vs_v16.png](releases/v17_safe/compare_vs_v16.png)

V18/V19 FLUX2 LoRA experiments are documented as research artifacts, but they are not recommended for final submission because they degraded the visual probe sample `11__011.png`.

This workspace is a `Project B / Task 2` virtual try-on pipeline built for a local `RTX 4050 Laptop GPU (6GB VRAM)` under tight memory constraints.

The design goal is not to chase the heaviest model. It is to maximize course score with a pipeline that is:

- fully automatic
- reproducible
- local only
- strong on garment fidelity, identity preservation, and visual completeness

## Chosen Route

The current implementation uses a `CatVTON-first` strategy and borrows ideas from newer work where they are useful for a 6GB machine:

- `CatVTON`: lightweight diffusion try-on backbone
- `MV-VTON`: multi-reference garment logic when we later confirm multi-view garments or paired front/back references
- `FastFit / CatV2TON`: cross-image consistency via deterministic seeding and reusable conditioning flow

The currently verified local environment uses:

- `torch==2.4.0+cu121`
- `torchvision==0.19.0+cu121`
- `accelerate==0.31.0`
- a pinned `diffusers` commit: `56e772ab7ea797ff0fa220b644ebe3622167257d` from `2024-07-20`

That pinned `diffusers` revision is important. Newer heads import many unrelated modules and break CatVTON compatibility on this machine.

For network-limited servers, we also support installing that exact `diffusers` revision from a local tarball in `external/` instead of cloning from GitHub during setup.

Primary references:

- CatVTON paper: <https://arxiv.org/abs/2407.15886>
- CatVTON code: <https://github.com/Zheng-Chong/CatVTON>
- MV-VTON paper: <https://arxiv.org/abs/2404.17364>
- MV-VTON code: <https://github.com/hywang2002/MV-VTON>
- OmniVTON code: <https://github.com/Jerome-Young/OmniVTON>

## Workspace Layout

- `configs/`: project and inference configs
- `docs/`: technical plan and setup notes
- `external/`: reference repositories and model cache root
- `manifests/`: generated pair lists for inference
- `reports/`: report template and experiment notes
- `scripts/`: WSL bootstrap and run entry points
- `src/task2_vton/`: reusable Python package code
- `tools/`: CLI utilities for manifest building, environment checks, and inference

## Runtime Profiles

- `configs/low_vram_catvton.yaml`: the verified local `WSL + RTX 4050 6GB` fallback profile
- `configs/server_catvton_a6000.yaml`: the upgraded `RTX A6000` server profile for higher-quality generation
- `scripts/setup_wsl_env.sh`: local WSL environment bootstrap
- `scripts/run_task2_wsl.sh`: local WSL run entry point
- `scripts/setup_server_env.sh`: server environment bootstrap that keeps env/package/cache data off the full system disk
- `scripts/run_task2_server.sh`: server run entry point, defaulting to `GPU 1`

## Practical Assumption

The handout mentions an official output format, but that exact spec is not present in the current workspace. To stay unblocked, the pipeline is manifest-driven:

- if the course staff gives a pairing list, we can plug it in directly
- if not, we can generate `cartesian`, `zip`, or custom manifests automatically

This keeps the system automatic while making the final export format easy to adapt.

## Recommended Start Order

1. Read [docs/technical_plan.md](D:/project/DL/docs/technical_plan.md)
2. Set up WSL with [docs/wsl_setup.md](D:/project/DL/docs/wsl_setup.md)
3. Review the latest server notes in [docs/server_execution.md](D:/project/DL/docs/server_execution.md)
4. Review the first full batch findings in [docs/server_batch_review.md](D:/project/DL/docs/server_batch_review.md)
5. Review the challenger plan in [docs/idm_vton_challenger.md](D:/project/DL/docs/idm_vton_challenger.md)
6. Review the server challenger path in [docs/idm_vton_server_plan.md](D:/project/DL/docs/idm_vton_server_plan.md)
7. Build a test manifest with `python tools/build_manifest.py`
8. Run `python tools/check_environment.py --config configs/low_vram_catvton.yaml`
9. Run a small smoke inference with `python tools/run_task2_tryon.py --config configs/low_vram_catvton.yaml --manifest manifests/taskb_smoke.csv --limit 2`

## Remote Server Path

The current remote deployment target is:

- project root: `/data2/hwang418/task2_project`
- conda env prefix: `/data2/hwang418/conda_envs/task2-vton`
- Hugging Face cache: `/data2/hwang418/hf_cache`
- default GPU: `GPU 1`

Recommended commands on the server:

```bash
cd /data2/hwang418/task2_project
bash scripts/setup_server_env.sh /data2/hwang418/task2_project
bash scripts/run_task2_server.sh /data2/hwang418/task2_project --limit 1
```

That route avoids the almost-full `/` filesystem and gives us a clean upgrade path from the local baseline to the A6000 profile.

## First Deliverable We Are Optimizing For

The first complete version of this project should:

- run end-to-end on the local machine
- generate reproducible outputs from a manifest
- use automatic masking
- save outputs in a clean directory structure
- produce material for the final report and ablations

## Verified Result

One real smoke sample has already been generated successfully on this machine:

- output: [1__01.png](D:/project/DL/outputs/catvton_low_vram/1__01.png)
- debug grid: [1__01.png](D:/project/DL/outputs/catvton_low_vram/_debug/1__01.png)
