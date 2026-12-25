简体中文 | [English](./det.md)

# Benchmark — YOLOv5 object detection

| item | value |
|---|---|
| task | object detection, `yolov5s`, `yolov5m`, `yolov5l`, `yolov5x` (v7.0 weights) |
| chip | NX-7100-D032-L EVB S 32G |
| precision | FP16 (BSTNNX `f16`) |
| input | 640x640 RGB (letterbox), batch 1 |
| metric | FPS, pure inference, submit+wait included, pre/post-processing excluded |
| tool | `bsnn-sampbench`, board hardware pipeline |
| iterations | 1000, 4 parallel; three runs per model |
| runtime | libbsnnrt v1.5.7 |

## Measured FPS

Retested on the NX-7100-D032-L board with `bsnn-sampbench -l 1000 -p 4` (pure inference):

| model | FPS |
|---|---:|
| `yolov5s` | 1054.95 |
| `yolov5m` | 518.60 |
| `yolov5l` | 272.97 |
| `yolov5x` | 143.23 |

## Reproduce

```bash
# host side: push packages
bash tools/deploy_to_board.sh <board-ip> <password> a2000l

# board side: single model
/userdata/bsnn/app/bsnn-sampbench -m model/a2000l/<variant>/metadata.bin -l 1000 -p 4

# board side: all 4
bash tools/benchmark_all.sh a2000l 1000
```

Functional check with a result image (CPU sigmoid + anchor decode + NMS included):

```bash
cd runtime/cpp && bash build.sh
./build/yolov5_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/<variant> -o ./output/result.jpg
```

Environment: [runtime_envs.md](../../runtime_envs.md); per-package SHA256: [manifest.yaml](../../manifest.yaml).
