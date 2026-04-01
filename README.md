# Scale2CAD

**Confidence-aware photo-to-annotated-STEP CAD reconstruction pipeline.**

Scale2CAD reconstructs a physical 3D object from one or multiple casual photos,
assigns per-face geometric confidence scores, and exports an annotated STEP file
(with GREEN/AMBER/RED face colouring) alongside a PDF fitness report.

---

## Scientific Basis

| Component | Reference |
|-----------|-----------|
| SAM segmentation | Kirillov et al., ICCV 2023 |
| TripoSR single-image 3D | Tochilkin et al., arXiv:2403.02156 |
| DUSt3R multi-view | Wang et al., CVPR 2024 |
| MASt3R (preferred) | Leroy et al., arXiv:2406.09756 |
| Uncertainty principle | Goli et al. (Bayes' Rays), CVPR 2024 — adapted for explicit mesh faces |

---

## Hardware Requirements

| Component | Spec |
|-----------|------|
| GPU | RTX 3050, **6 GB VRAM** (enforced — models load sequentially) |
| OS | Ubuntu 24.04 (tested) |
| Python | 3.10 |

VRAM budget per stage (never two heavy models simultaneously):

| Stage | Model | VRAM |
|-------|-------|------|
| 1 | SAM ViT-H | ~2.4 GB |
| 2A | TripoSR | ~3.0 GB |
| 2B | MASt3R / DUSt3R | ~2.5 GB |
| 3–6 | CPU only | 0 |

---

## Installation

### 1. Clone and create the conda environment

```bash
git clone https://github.com/yourname/scale2cad.git
cd scale2cad

conda env create -f environment.yml
conda activate scale2cad
```

### 2. Install source-only packages

```bash
# SAM
pip install git+https://github.com/facebookresearch/segment-anything.git

# TripoSR
pip install git+https://github.com/VAST-AI-Research/TripoSR.git

# MASt3R (includes DUSt3R as a submodule)
pip install git+https://github.com/naver/mast3r.git
```

### 3. Download model weights

**SAM ViT-H** (~2.4 GB):
```bash
mkdir -p weights
python - <<'EOF'
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id="ybelkada/segment-anything",
    filename="checkpoints/sam_vit_h_4b8939.pth",
    local_dir="weights/",
)
EOF
# Rename if needed:
mv weights/checkpoints/sam_vit_h_4b8939.pth weights/sam_vit_h_4b8939.pth
```

**TripoSR** (downloaded automatically from HuggingFace on first run via
`stabilityai/TripoSR`).

**MASt3R** (downloaded automatically from HuggingFace on first run via
`naver/MASt3R_ViTLarge_BaseDecoder512_catmlpdpt_metric`).

---

## Usage

### Single-image mode

```bash
python main.py \
  --mode single \
  --image photo.jpg \
  --tick-mm 10
```

Requirements:
- A ruler with visible tick marks must appear in the **bottom 20%** of the image.
- `--tick-mm` is the physical spacing between ruler ticks (default: 10 mm).

### Multi-view mode *(recommended — superior geometry and confidence)*

```bash
python main.py \
  --mode multi \
  --images img1.jpg img2.jpg img3.jpg img4.jpg \
  --ruler-image img1.jpg \
  --tick-mm 10
```

Requirements:
- **3–8 images** covering the object from different angles.
- At least **one image must contain a visible ruler** (specify with `--ruler-image`).
- No calibration rig needed — MASt3R/DUSt3R handles uncalibrated cameras.

> **Why multi-view is better:**
> - Reprojection error across views is a direct geometric signal (not a perturbation proxy).
> - Faces are labelled OBSERVED if visible from ANY camera — fewer HALLUCINATED faces.
> - H4 hypothesis test quantifies this advantage on matched objects.

### All options

```
--output-dir DIR    Output directory (default: scale2cad_outputs/)
--alpha FLOAT       Fusion weight α in C(f)=α·S1+(1-α)·S2 (default: 0.5)
--no-step           Skip pythonocc STEP export; write OBJ only
--device            cuda / cpu / auto (default: auto)
--sam-checkpoint    Path to SAM weights (default: weights/sam_vit_h_4b8939.pth)
--n-passes INT      TripoSR perturbation passes for single-image (default: 5)
-v, --verbose       Enable DEBUG logging
```

---

## Output Files

For each run a timestamped `run_id` is generated. The following files are written
to `--output-dir`:

| File | Description |
|------|-------------|
| `{run_id}_annotated.step` | STEP file with per-face confidence colours |
| `{run_id}_annotated.obj` | OBJ fallback (if pythonocc unavailable) |
| `{run_id}_fitness_report.pdf` | PDF report with statistics and figures |
| `{run_id}_report.json` | Full metadata: config, git hash, all metrics |
| `{run_id}_confidence.png` | Confidence histogram + tier pie chart |
| `{run_id}_aucsc.png` | AUCSC sparsification curve |
| `{run_id}_mesh_views.png` | Front/side/back views coloured by C(f) |
| `{run_id}_cameras.png` | Camera pose visualisation (multi-view only) |

---

## Confidence Annotation

Each mesh face is assigned a fused confidence:

```
C(f) = α · S1(f) + (1−α) · S2(f)
```

| Signal | Description |
|--------|-------------|
| **S1(f)** | Geometric confidence — stddev across aligned meshes (single) or reprojection error (multi) |
| **S2(f)** | Visibility confidence — ray-cast from all camera positions |

| Tier | Threshold | STEP colour |
|------|-----------|-------------|
| HIGH | C(f) ≥ 0.7 | 🟢 GREEN (0.18, 0.65, 0.34) |
| MID | 0.4 ≤ C < 0.7 | 🟡 AMBER (0.90, 0.65, 0.10) |
| LOW | C(f) < 0.4 | 🔴 RED (0.85, 0.15, 0.15) |

---

## Evaluation Hypotheses

The pipeline automatically runs four statistical tests:

| Test | Claim |
|------|-------|
| **H1** | HIGH-tier faces have lower error than LOW-tier (paired t-test, p < 0.05) |
| **H2** | Pearson r(C(f), 1/error) > 0.6 |
| **H3** | AUCSC(S1+S2) > AUCSC(S1) AND > AUCSC(S2) |
| **H4** | Multi-view reprojection error < single-image σ proxy (requires both modes) |

Results are printed to stdout and saved in the JSON report.

---

## Running Tests

```bash
# All unit tests (no GPU required, models mocked)
pytest scale2cad/tests/ -v

# Specific test module
pytest scale2cad/tests/test_confidence_mapper.py -v

# Integration test only
pytest scale2cad/tests/test_integration.py -v
```

---

## Project Structure

```
scale2cad/
├── config.py                  # Config dataclass — single source of truth
├── pipeline.py                # run_pipeline() orchestrator
├── exceptions.py              # All custom exceptions
├── main.py                    # CLI entry point
├── stages/
│   ├── vision_scaler.py       # Stage 1: SAM + ruler detection
│   ├── triposr_engine.py      # Stage 2A: single-image path
│   ├── dust3r_engine.py       # Stage 2B: multi-view path
│   ├── confidence_mapper.py   # Stage 3: S1(f)
│   ├── visibility_tagger.py   # Stage 4: S2(f) ← novel contribution
│   ├── cad_exporter.py        # Stage 5: scale + STEP/OBJ
│   └── fitness_report.py      # Stage 6: PDF + JSON
├── utils/
│   ├── memory.py              # VRAMManager
│   ├── perturbations.py       # Deterministic image augmentation
│   ├── visualization.py       # All matplotlib plots
│   └── evaluation.py          # H1–H4, AUCSC
├── tests/
│   ├── test_vision_scaler.py
│   ├── test_confidence_mapper.py
│   ├── test_visibility_tagger.py
│   └── test_integration.py
├── environment.yml
├── requirements.txt
└── README.md
```

---

## Graceful Degradation

| Failure | Fallback |
|---------|---------|
| MASt3R import error | DUSt3R |
| DUSt3R fails | Abort with clear error |
| pythonocc unavailable | OBJ export |
| open3d ICP fails | Centroid-only alignment |
| < 3 TripoSR passes | `InsufficientPassesError` |
| < 3 multi-view images | `InsufficientViewsError` |
| Any visualisation error | Logged and skipped (pipeline continues) |

---

## Citation

If you use Scale2CAD in your research, please cite the underlying methods:

```
@inproceedings{kirillov2023sam, title={Segment Anything}, author={Kirillov et al.}, booktitle={ICCV}, year={2023}}
@article{tochilkin2024triposr, title={TripoSR}, author={Tochilkin et al.}, journal={arXiv:2403.02156}, year={2024}}
@inproceedings{wang2024dust3r, title={DUSt3R}, author={Wang et al.}, booktitle={CVPR}, year={2024}}
@article{leroy2024mast3r, title={MASt3R}, author={Leroy et al.}, journal={arXiv:2406.09756}, year={2024}}
@inproceedings{goli2024bayesrays, title={Bayes' Rays}, author={Goli et al.}, booktitle={CVPR}, year={2024}}
```
