[English](./det_en.md) | 简体中文

# Benchmark — YOLOv5 目标检测

| 项目 | 值 |
|---|---|
| 任务 | 目标检测，`yolov5s`, `yolov5m`, `yolov5l`, `yolov5x`（v7.0 权重） |
| 芯片 | NX-7100-D032-M EVB S 32G |
| 精度 | FP16（BSTNNX `f16`） |
| 输入 | 640×640 RGB（letterbox），batch 1 |
| 指标 | FPS，纯推理，含提交与等待，不含前后处理 |
| 工具 | `bsnn-sampbench`，板端硬件管线 |
| 迭代 | 1000，4 并行；每个模型重复 3 次 |
| runtime | libbsnnrt v1.5.7 |

## 实测 FPS

NX-7100-D032-M 板端复测结果（`bsnn-sampbench -l 1000 -p 4`，纯推理）：

| 模型 | FPS |
|---|---:|
| `yolov5s` | 1054.95 |
| `yolov5m` | 518.60 |
| `yolov5l` | 272.97 |
| `yolov5x` | 143.23 |

## 复现

```bash
# 主机侧推包
bash tools/deploy_to_board.sh <board-ip> <password> a2000l

# 板端单模型
/userdata/bsnn/app/bsnn-sampbench -m model/a2000l/<variant>/metadata.bin -l 1000 -p 4

# 板端全部 4 个
bash tools/benchmark_all.sh a2000l 1000
```

功能验证，出结果图（含 CPU 端 sigmoid + anchor decode + NMS）：

```bash
cd runtime/cpp && bash build.sh
./build/yolov5_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/<variant> -o ./output/result.jpg
```

环境说明见 [runtime_envs.md](../../runtime_envs.md)；各包 SHA256 见 [manifest.yaml](../../manifest.yaml)。
