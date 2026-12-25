[English](./README_en.md) | 简体中文

# conversion — 模型编译

> 流程：v7.0 官方 .pt 导出 raw 三头 ONNX，再经 docker 工具链编译为 BSTNNX FP16，目标芯片 **NX-7100-D032-L**。

```
.pt --export_onnx_yolov5.py--> .onnx --compile.sh (docker bst_run)--> model/a2000l/<variant>/
```

| 文件 | 说明 |
|---|---|
| `export_onnx_yolov5.py` | v7.0 官方权重导出，opset 17、640×640、raw 三头（sigmoid/anchor decode 留 CPU） |
| `assets/pt/`、`assets/onnx/` | 上游权重与导出 ONNX，已随仓库提供 |
| `assets/MANIFEST.txt` | 全部资产的大小与 SHA256 清单，校验用 `tools/verify_assets.py` |
| `compile.sh [variant] [onnx_dir]` | 批量编译，docker 镜像 `bst_ai_tools:2.2.0-a2000l` |

## 使用方法

```bash
# 1. 校验仓内资产完整性
bash ../tools/download_assets.sh

# 2. 编译
bash compile.sh                      # 全部 4 个规格
bash compile.sh yolov5s              # 单个规格

# 3. 校验产物（先拷入 model/a2000l/）
python3 ../tools/verify_models.py --repo ..
```

编译参数：

```bash
bst_run -m=<variant>.onnx -it=f16 -t=A2000L -sr -ss --no-color
```

- `-it=f16`：FP16 编译，无需量化或校准
- `-sr -ss`：只编译，不生成 Golden、不仿真
- 产物为每模型 5 个文件：metadata、weight_0、weight_1、low_level_dag_0、rvv_lib

## 输出布局说明

导出走 raw 三头（`Detect.forward` 被 monkeypatch 成只返回三个卷积输出）：

| 输出 | 形状 | stride | anchor |
|---|---|---|---|
| `output0` | `[1,255,80,80]` | 8 | (10,13)(16,30)(33,23) |
| `output1` | `[1,255,40,40]` | 16 | (30,61)(62,45)(59,119) |
| `output2` | `[1,255,20,20]` | 32 | (116,90)(156,198)(373,326) |

内存布局为 `[3,85,side,side]`：dim0 = anchor 序号，85 = 4 box + 1 obj + 80 类 logits。
sigmoid、grid/anchor decode、NMS 在 CPU 完成，实现见
[../runtime/python/pybsnn_demo.py](../runtime/python/pybsnn_demo.py)（`_decode`）与
[../runtime/cpp/src/image_process.cpp](../runtime/cpp/src/image_process.cpp)（`yolov5_det_postprocess`）。

## 说明

- 全部规格按 640×640 编译
- 整体转换、整体编译，无模型切分
