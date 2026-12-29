简体中文 | [English](./README.md)

# benchmarks — On-board FPS

> YOLOv5 object detection FPS measured on NX-7100-D032-M.

## Measured FPS

| model | FPS |
|---|---:|
| `yolov5s` | **1054.95** |
| `yolov5m` | **518.60** |
| `yolov5l` | **272.97** |
| `yolov5x` | **143.23** |

Conditions and per-model commands: [a2000l/det.md](./a2000l/det.md).

## Reproduce

```bash
# host side: push packages
bash tools/deploy_to_board.sh <board-ip> <password> a2000l

# board side: all 4 sizes
bash tools/benchmark_all.sh a2000l 1000
```

> batch 1, board hardware pipeline, pure inference. Environment: [runtime_envs.md](../runtime_envs.md).
