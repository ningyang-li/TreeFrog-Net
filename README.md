# 🐸 TreeFrog-Net

**TreeFrog-Net** is bio-insprired model for digital orthophoto mapping based lunar landform recognition.
In one forward pass it produces instance masks, semantic segmentation, and bounding boxes.


## 📦 What's Inside

```
├── train_net.py            # 🚀 training / evaluation entry point
├── treefrog/               # 🧠 core package
│   ├── config.py           #    custom config registration
│   ├── data/               #    dataset mappers (LSJ augmentation + FMSP pseudo-labels)
│   ├── evaluation/         #    instance & semantic segmentation evaluators
│   ├── modeling/
│   │   ├── backbone/           # feature extraction
│   │   ├── pixel_decoder/      # pixel decoder (custom CUDA op in ops/)
│   │   ├── transformer_decoder/# query decoder
│   │   ├── treefrog_modules/   # ✨ plug-in modules: FMSP / HAS / SSFE
│   │   └── criterion.py, matcher.py, model_head.py
│   └── utils/
├── model_zoo/shared/       # 🛠️ trainer utilities (best-model saving, final checkpoint,
│                           #    GPU-memory logging, area-range settings)
└── configs/                # ⚙️ Base config + per-dataset configs (ChangE / LU / L4)```

## ⚙️ Requirements

- Python >= 3.10, PyTorch >= 2.0 (CUDA build)
- detectron2 (source install), fvcore, pycocotools
- opencv-python, timm, numpy, pandas, matplotlib

## 🔧 Installation

```bash
# 1. After installing PyTorch, install detectron2
pip install 'git+https://github.com/facebookresearch/detectron2.git'

# 2. Install the remaining dependencies
pip install fvcore pycocotools opencv-python timm pandas matplotlib

# 3. Compile the CUDA op (required; run from the repo root)
cd treefrog/modeling/pixel_decoder/ops
python setup.py build install        # or: bash make.sh
```

## 🗂️ Dataset Preparation

Datasets follow this layout (COCO polygon annotations, single category with `category_id = 0`):

```
datasets/<NAME>/
├── train2017/  val2017/  test2017/          # images (jpg/png)
└── annotations/
    ├── instances_sem_<split>.json           # COCO instance annotations (polygon, bbox, area)
    └── sem/<split>/<image_stem>.png         # semantic GT, uint8, background 0 / foreground 1
```

Select a dataset via the **`TREEFROG_DATASET` environment variable** (the `<NAME>` above;
defaults to `LU`). The three splits are registered as `train2017 / val2017 / test2017`
and referenced by the configs.

## 🏋️ Training

```bash
TREEFROG_DATASET=<NAME> python train_net.py --num-gpus 1 \
    --config-file configs/treefrog_<NAME>.yaml
```

- Append config overrides directly on the command line (no file editing needed):
  ```bash
  ... OUTPUT_DIR ./output-xxx MODEL.SEM_SEG_HEAD.TRANSFORMER_ENC_LAYERS 4
  ```
- 🔁 Resume from an interruption: add `--resume` (requires `last_checkpoint` in the output dir).
  Weights-only warm start: `--resume_weights_only --start-iter <N> MODEL.WEIGHTS <path>`.
- During training, everything is handled automatically:
  - 📈 evaluation on `DATASETS.TEST` every `TEST.EVAL_PERIOD` iterations; the best model is
    saved as `model_best.pth` (default criterion: segm/AP50);
  - 💾 each eval round's prediction JSONs and metrics are snapshotted to
    `OUTPUT_DIR/eval_rounds/iter_XXXXXX/`;
  - 🏁 `model_final.pth` is saved at the end.

## 📊 Evaluation

```bash
TREEFROG_DATASET=<NAME> python train_net.py --num-gpus 1 \
    --config-file configs/treefrog_<NAME>.yaml --eval_only \
    MODEL.WEIGHTS <OUTPUT_DIR>/model_best.pth
```

Metrics are printed and written to the output directory; prediction JSONs land in
`OUTPUT_DIR/inference/`:

- `coco_instances_results.json` — instance predictions (RLE masks + boxes + scores)
- `sem_seg_predictions.json` — semantic segmentation predictions (RLE)

## 📁 Output Directory Structure

```
output-xxx/
├── config.yaml / log.txt / metrics.json / events.out.tfevents.*
├── model_best.pth / model_final.pth
├── best_eval_results.txt        # 🥇 full metrics of the best eval round
├── inference/                   # prediction JSONs of the latest eval round
```
