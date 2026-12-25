简体中文 | [English](./README.md)

# conversion — Model compilation

> Pipeline: v7.0 official .pt to raw-three-head ONNX, then BSTNNX FP16 compile via the docker toolchain, target chip **NX-7100-D032-L**.

```
.pt --export_onnx_yolov5.py--> .onnx --compile.sh (docker bst_run)--> model/a2000l/<variant>/
```

| file | description |
|---|---|
| `export_onnx_yolov5.py` | export from v7.0 official weights, opset 17, 640x640, raw three heads (sigmoid/anchor decode on CPU) |
| `assets/pt/`, `assets/onnx/` | upstream checkpoints and exported ONNX, committed in-repo |
| `assets/MANIFEST.txt` | size + SHA256 list of all assets, checked by `tools/verify_assets.py` |
| `compile.sh [variant] [onnx_dir]` | batch compile, docker image `bst_ai_tools:2.2.0-a2000l` |

## Usage

```bash
# 1. verify in-repo assets
bash ../tools/download_assets.sh

# 2. compile
bash compile.sh                      # all 4 sizes
bash compile.sh yolov5s              # single size

# 3. verify outputs (copy into model/a2000l/ first)
python3 ../tools/verify_models.py --repo ..
```

Compile flags:

```bash
bst_run -m=<variant>.onnx -it=f16 -t=A2000L -sr -ss --no-color
```

- `-it=f16`: FP16 compile, no quantization or calibration
- `-sr -ss`: compile only, no Golden, no simulation
- each model produces 5 files: metadata, weight_0, weight_1, low_level_dag_0, rvv_lib

## Output layout

The export keeps the three raw heads (`Detect.forward` monkeypatched to return
the conv outputs only):

| output | shape | stride | anchors |
|---|---|---|---|
| `output0` | `[1,255,80,80]` | 8 | (10,13)(16,30)(33,23) |
| `output1` | `[1,255,40,40]` | 16 | (30,61)(62,45)(59,119) |
| `output2` | `[1,255,20,20]` | 32 | (116,90)(156,198)(373,326) |

Memory layout is `[3,85,side,side]`: dim0 = anchor index, 85 = 4 box + 1 obj + 80
class logits. Sigmoid, grid/anchor decode and NMS run on CPU; implementations in
[../runtime/python/pybsnn_demo.py](../runtime/python/pybsnn_demo.py) (`_decode`) and
[../runtime/cpp/src/image_process.cpp](../runtime/cpp/src/image_process.cpp)
(`yolov5_det_postprocess`).

## Notes

- all sizes compiled at 640x640
- whole-graph conversion and compile, no model splitting
