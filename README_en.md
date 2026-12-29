简体中文 | [English](./README.md)

# sesamex-nx7-yolov5

YOLOv5 object detection for BST **NX-7100-D032-M** — yolov5{s,m,l,x} (v7.0 official weights), 4 BSTNNX FP16 packages, verified on board (C++ & Python demo).

- **Purpose**: Locate and classify 80 COCO object classes in a single image, output axis-aligned boxes + class + confidence.
- **Upstream**: Ultralytics YOLOv5 v7.0 (AGPL-3.0)
- **Toolchain**: `bst_ai_tools:2.2.0-a2000l` (bst_run 2.2.0, compile-only `-sr -ss`)
- **Board runtime**: libbsnnrt v1.5.7 (BSNN 0.13 API), OpenCV 4.6, Ubuntu 24.04 aarch64

## Models & parameters

| item | value |
|---|---|
| input | 640x640 RGB (letterbox, gray 114, /255), FP16, batch 1 |
| output | 3 raw heads, memory layout `[3,85,side,side]`: output0 `[1,255,80,80]` (stride 8), output1 `[1,255,40,40]` (stride 16), output2 `[1,255,20,20]` (stride 32) |
| head layout | dim0 = anchor index (3 anchors per stride), 85 = 4 box (cx,cy,w,h) + 1 obj + 80 class scores (all logits) |
| post-process | CPU: sigmoid → anchor/grid decode → conf 0.25 filter → NMS (IoU 0.45) → letterbox inverse |
| anchor table | P3/8: (10,13)(16,30)(33,23); P4/16: (30,61)(62,45)(59,119); P5/32: (116,90)(156,198)(373,326) |
| decode formula | `cx = (σ(x)·2 − 0.5 + gx)·stride`, `w = (σ(w)·2)²·anchor_w` |

Classes: 80 (COCO). Raw three-head export — sigmoid / anchor decode / NMS all on CPU
(`pybsnn_demo.py` and C++ `yolov5_det_postprocess` both implement it).

## Supported models & on-board FPS

> Conditions: NX-7100-D032-M, pure inference, batch 1; `bsnn-sampbench -l 1000 -p 4`, three runs per model averaged.

| model | FPS |
|---|---:|
| `yolov5s` | 1054.95 |
| `yolov5m` | 518.60 |
| `yolov5l` | 272.97 |
| `yolov5x` | 143.23 |

Per-package SHA256 + validation: [manifest.yaml](./manifest.yaml) — recheck with `python3 tools/verify_models.py`.
Environment details: [runtime_envs.md](./runtime_envs.md).

## Layout

```
conversion/    pt→onnx export (raw three heads), batch compile script, upstream assets
model/a2000l/  4 compiled packages (5 files each)
runtime/cpp/   on-board C++ demo (CMake)
runtime/python/ on-board Python demo (ctypes → libbsnnrt, self-contained)
evaluator/     validation (MAE + cosine similarity, 100 random COCO images)
benchmarks/    on-board FPS results and how to reproduce them
test_data/     test images
tools/         verify / download / deploy / benchmark helpers
```

## Conversion

> Pipeline: v7.0 official .pt to raw-three-head ONNX; runs on the x86 host.

```bash
# yolov5 v7.0 source is needed to load the checkpoints
git clone -b v7.0 https://github.com/ultralytics/yolov5 /tmp/yolov5-code
pip3 install torch onnx

cd conversion
python3 export_onnx_yolov5.py --yolov5-code /tmp/yolov5-code \
    --pt-dir assets/pt --out-dir assets/onnx
# -> conversion/assets/onnx/yolov5{s,m,l,x}.onnx (opset 17, 640x640, raw heads)
```

> `export_onnx_yolov5.py` monkeypatches `Detect.forward` to export the three raw
> conv outputs only (view+permute+sigmoid+anchor decode stay on CPU), so the ONNX
> outputs have layout `[1,3·85,side,side]`.

The .pt/.onnx files are committed under [conversion/assets/](./conversion/assets/) —
verify with `bash tools/download_assets.sh` or `python3 tools/verify_assets.py`
(SHA256 in [conversion/assets/MANIFEST.txt](./conversion/assets/MANIFEST.txt)).

## Compile

> Pipeline: ONNX to BSTNNX FP16; runs on the x86 host inside the docker toolchain.

```bash
cd conversion && bash compile.sh              # all 4 sizes -> conversion/output/a2000l/
python3 ../tools/verify_models.py             # after copying into ../model/a2000l
```

Compile flags: `bst_run -m=<onnx> -it=f16 -t=A2000L -sr -ss --no-color`.

## On-board test

> Environment: NX-7100-D032-M, Ubuntu 24.04 aarch64.

```bash
# C++
bash tools/deploy_to_board.sh <board-ip> <root-password> a2000l
cd runtime/cpp && bash build.sh
./build/yolov5_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov5s -o ./output/result.jpg

# Python (ctypes, no pybsnn wheel needed)
cd runtime/python
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov5s --loop 100

# pure-inference FPS
/userdata/bsnn/app/bsnn-sampbench -m model/a2000l/yolov5s/metadata.bin -l 1000 -p 4
```

## Visual example

Input `test_data/bus.jpg`, model `yolov5s`, measured on-board NX-7100-D032-M output
(bus 0.76 + 4x person, C++/Python agree):

| | file |
|---|---|
| C++ demo output | [test_data/yolov5s_cpp_a2000l.jpg](./test_data/yolov5s_cpp_a2000l.jpg) |
| Python demo output | [test_data/yolov5s_py_a2000l.jpg](./test_data/yolov5s_py_a2000l.jpg) |

Reproduce (on the board):

```bash
# C++ (Inference 1.0 ms / 164-FPS class; detects bus 0.76 + person 0.82/0.78/0.81/0.47)
./build/yolov5_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov5s -o out.jpg
# output should match test_data/yolov5s_cpp_a2000l.jpg

# Python (same 5 detections as C++)
cd ../python && python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov5s -o out.jpg
# output should match test_data/yolov5s_py_a2000l.jpg
```

## Validation standard

100 images picked at random from COCO val2017. Validation metrics: **MAE** and
**cosine similarity**.

- Board package (`pybsnn` backend) vs upstream ONNX (onnxruntime FP32 reference),
  compared tensor by tensor;
- Metric definitions:

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

- a tensor PASSES at cosine >= 0.99; the model result is its worst tensor;
- see [evaluator/README.md](./evaluator/README.md).

Measured results (100 random COCO val2017 images, per-tensor, three heads scored individually):

| model | tensors passed | min cosine | max MAE | result |
|---|---|---|---|---|
| `yolov5s` | 3/3 | 0.999990 | 0.010904 | PASS |
| `yolov5m` | 3/3 | 0.999999 | 0.004808 | PASS |
| `yolov5l` | 3/3 | 0.999984 | 0.009218 | PASS |
| `yolov5x` | 3/3 | 0.999986 | 0.009862 | PASS |

## License

- Code / configs / docs: Apache-2.0, see [LICENSE](./LICENSE).
- Model weights (model/ packages and upstream .pt/.onnx): Ultralytics YOLOv5 is AGPL-3.0;
  the compiled packages inherit it. Commercial use requires an Ultralytics license.
