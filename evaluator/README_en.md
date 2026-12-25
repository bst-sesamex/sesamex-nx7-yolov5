简体中文 | [English](./README.md)

# evaluator — Accuracy validation

> Per-tensor comparison between the board package and the upstream ONNX, metrics: MAE and cosine similarity.

## Validation standard

100 images picked at random from COCO val2017; board package vs upstream ONNX
FP32 reference, per tensor (the three raw heads scored individually).

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

> a tensor PASSES at cosine >= 0.99; the model result is its worst tensor;
> zero-norm tensors are skipped.

## Measured results

| model | tensors passed | min cosine | max MAE | result |
|---|---|---|---|---|
| `yolov5s` | 3/3 | 0.999990 | 0.010904 | PASS |
| `yolov5m` | 3/3 | 0.999999 | 0.004808 | PASS |
| `yolov5l` | 3/3 | 0.999984 | 0.009218 | PASS |
| `yolov5x` | 3/3 | 0.999986 | 0.009862 | PASS |

> Conditions: NX-7100-D032-L, 100 random COCO val2017 images (seed 0).

## Usage

Two scripts with split roles: `eval_collect_board.py` runs the compiled package
**on the board** and saves raw outputs; `eval_validate.py` runs the ONNX
reference **on the PC** and scores.

```bash
# 1. board: run the package on 100 COCO val2017 images, save raw outputs
python3 eval_collect_board.py \
    --model ../model/a2000l/yolov5s --task det \
    --images /data/coco/val2017 --limit 100 --seed 0 \
    --save-out raw_yolov5s.npz

# 2. PC: same images through the upstream ONNX FP32 reference
python3 eval_validate.py --backend onnx \
    --model ../conversion/assets/onnx/yolov5s.onnx --task det \
    --images /path/to/coco/val2017 --limit 100 --seed 0 \
    --save-out raw_onnx_yolov5s.npz

# 3. score (on the PC)
python3 eval_validate.py --compare raw_onnx_yolov5s.npz raw_yolov5s.npz
```

> Image selection is defined by the directory and `--seed` (default 0); both
> backends must use the same `--images` and `--seed`.
> det preprocessing: letterbox 640 RGB/255; the three raw heads are compared as
> raw `[3,85,side,side]` outputs.

## Pre/post-processing consistency

- PC reference (onnxruntime) and board use the **identical** letterbox
  preprocessing and image order;
- the comparison is on **raw model outputs** (no decode/NMS), so the metrics
  reflect compile accuracy only.
