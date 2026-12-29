简体中文 | [English](./README_en.md)

# benchmarks — 板端 FPS 实测

> YOLOv5 目标检测在 NX-7100-D032-M 上的板端 FPS 实测。

## 实测 FPS

| 模型 | FPS |
|---|---:|
| `yolov5s` | **1054.95** |
| `yolov5m` | **518.60** |
| `yolov5l` | **272.97** |
| `yolov5x` | **143.23** |

详细测试条件与逐模型复现命令见 [a2000l/det.md](./a2000l/det.md)。

## 复现

```bash
# 主机侧推包
bash tools/deploy_to_board.sh <board-ip> <password> a2000l

# 板端全部 4 个规格
bash tools/benchmark_all.sh a2000l 1000
```

> batch 1，板端硬件管线纯推理。环境见 [runtime_envs.md](../runtime_envs.md)。
