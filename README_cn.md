[English](./README_en.md) | 简体中文

# sesamex-nx7-yolov5

YOLOv5 目标检测 在 BST **NX-7100-D032-M** 上的部署包 —— yolov5{s,m,l,x}（v7.0 官方权重）共 4 个 BSTNNX FP16 编译包，板端验证通过（C++ 与 Python demo）。

- **用途**：在单张图像中定位并识别 80 类常见物体（行人、车辆、动物、家具等），输出边界框 + 类别 + 置信度，是最通用的视觉感知任务。
- **上游**：Ultralytics YOLOv5 v7.0（AGPL-3.0）
- **工具链**：`bst_ai_tools:2.2.0-a2000l`（bst_run 2.2.0，compile-only `-sr -ss`）
- **板端 runtime**：libbsnnrt v1.5.7（BSNN 0.13 API），OpenCV 4.6，Ubuntu 24.04 aarch64

## 1. 模型与参数

| 参数 | 值 |
|---|---|
| 输入 | 640×640 RGB（letterbox，灰边 114，/255） |
| 输出 | 3 个 raw 头，内存布局 `[3,85,side,side]`：<br>output0 `[1,255,80,80]`（stride 8）、output1 `[1,255,40,40]`（stride 16）、output2 `[1,255,20,20]`（stride 32） |
| 头内布局 | dim0 = anchor 序号（每 stride 3 个 anchor），85 = 4 box(cx,cy,w,h) + 1 obj + 80 类分数（全 logits） |
| 后处理 | CPU：sigmoid → anchor/grid decode → conf≥0.25 过滤 → NMS(IoU 0.45) → letterbox 逆变换 |
| anchor 表 | P3/8: (10,13)(16,30)(33,23)；P4/16: (30,61)(62,45)(59,119)；P5/32: (116,90)(156,198)(373,326) |
| decode 公式 | `cx = (σ(x)·2 − 0.5 + gx)·stride`，`w = (σ(w)·2)²·anchor_w` |
| 类别数 | 80（COCO） |
| 精度 | FP16 |
| batch | 1 |

> 导出为 raw 三头（sigmoid + anchor decode 留在 CPU），runtime 里 `pybsnn_demo.py` 与 C++ `yolov5_det_postprocess` 均已实现该 decode。

## 2. 支持的模型与板端 FPS

> 测试条件：NX-7100-D032-M，纯推理，batch 1；`bsnn-sampbench -l 1000 -p 4`，每个模型重复 3 次取平均。

| 模型 | FPS |
|---|---:|
| `yolov5s` | 1054.95 |
| `yolov5m` | 518.60 |
| `yolov5l` | 272.97 |
| `yolov5x` | 143.23 |

> 板端硬件管线纯推理实测；测试环境见 [runtime_envs.md](./runtime_envs.md)。
> 各包 SHA256 见 [manifest.yaml](./manifest.yaml)，`python3 tools/verify_models.py` 可复验。

## 3. 目录结构

```
├── README.md / README_cn.md / README_en.md   本文件（中文 / 中文 / English）
├── use.md                       目录用途速览
├── runtime_envs.md              板端/工具链版本记录
├── LICENSE                      Apache-2.0（代码）；权重 AGPL-3.0 见 §9
├── manifest.yaml                BSTNNX 版本 + 各包 SHA256 + FPS + 验证结果索引
├── conversion/                  模型编译：pt→onnx 导出、批量编译脚本、上游资产
├── model/a2000l/                4 个编译产物包（每包 5 文件）
├── runtime/cpp/                 C++ 板端 demo（CMake）
├── runtime/python/              Python 板端 demo（ctypes 直调 libbsnnrt）
├── evaluator/                   验证脚本（MAE + 余弦相似度，100 张随机测试图）
├── benchmarks/                  板端 FPS 实测与复现方法
├── test_data/                   测试图
└── tools/                       校验/资产下载/上板/benchmark 脚本
```

每包固定 5 文件：`metadata.bin` / `weight_0.bin` / `weight_1.bin` / `low_level_dag_0.bin` / `rvv_lib.bin`。

## 4. 模型转换

> 流程：v7.0 官方 .pt 导出 raw 三头 ONNX；在 x86 主机上执行。

```bash
# 需要 yolov5 v7.0 源码（加载 pt 里的完整模型对象）
git clone -b v7.0 https://github.com/ultralytics/yolov5 /tmp/yolov5-code
pip3 install torch onnx

cd conversion
python3 export_onnx_yolov5.py --yolov5-code /tmp/yolov5-code \
    --pt-dir assets/pt --out-dir assets/onnx
# 产物: conversion/assets/onnx/yolov5{s,m,l,x}.onnx（opset 17, 640×640, raw 三头）
```

> `export_onnx_yolov5.py` 用 monkeypatch 替换 `Detect.forward`，只导出三个卷积 raw 输出
> （view+permute+sigmoid+anchor decode 全部留在 CPU），因此 ONNX 输出布局为
> `[1,3·85,side,side]`。

上游 `.pt`/`.onnx` **已随仓库提供**（[conversion/assets/pt](./conversion/assets/pt) 与
[conversion/assets/onnx](./conversion/assets/onnx)），无需外部下载；SHA256 清单见
[conversion/assets/MANIFEST.txt](./conversion/assets/MANIFEST.txt)，
`bash tools/download_assets.sh` 或 `python3 tools/verify_assets.py` 可校验完整性。

## 5. 模型编译

> 流程：ONNX 编译为 BSTNNX FP16；在 x86 主机上通过 docker 工具链执行。

```bash
cd conversion
bash compile.sh                 # 全部 4 个规格 → conversion/output/a2000l/
bash compile.sh yolov5s         # 只编译一个规格
# 编译完成后把 output/a2000l/<variant> 拷入 model/a2000l/，然后校验:
python3 ../tools/verify_models.py
```

编译参数（全部走 `bst_run` 命令行 flag，A2000 无 yaml 编译配置）：
`bst_run -m=<onnx> -it=f16 -t=A2000L -sr -ss --no-color`（640×640 RGB、scale 1/256、f16；2.2.0-a2000l 镜像为 compile-only，芯片注册表 board=False，无板端 stage；功能验证用 §6 的 demo）。

## 6. 板端测试

> 测试环境：NX-7100-D032-M，Ubuntu 24.04 aarch64。

### 6.1 C++ demo

> 新板前置条件：板端已装 libbsnnrt（v1.5.7，`/usr/lib/libbsnnrt.so` + `/usr/include/bsnn/bsnn.h`）与 OpenCV 4.x（cmake 自动探测）；均为 NX-7100-D032-M 出厂镜像自带，无需额外安装。

```bash
# 上板（主机侧，板 IP/密码作参数）
bash tools/deploy_to_board.sh <board-ip> <root-password> a2000l

# 板上编译（cmake + g++，OpenCV 4.x，libbsnnrt 0.13 API）
cd runtime/cpp && bash build.sh

# 运行（对 test_data/bus.jpg 出结果图）
bash run_demo.sh            # 等价于下面一行
./build/yolov5_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov5s -o ./output/result.jpg
```

### 6.2 Python demo

> 通过 ctypes 直调 libbsnnrt，自包含，无需 pybsnn wheel。

```bash
cd runtime/python
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov5s
python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov5s --loop 100   # 附 FPS
```

### 6.3 纯推理 FPS

> 使用板端 bsnn-sampbench 工具。

```bash
/userdata/bsnn/app/bsnn-sampbench -m model/a2000l/yolov5s/metadata.bin -l 1000 -p 4
# 或一键全部 4 个规格:
bash tools/benchmark_all.sh a2000l 1000
```

## 7. 可视化示例

输入 `test_data/bus.jpg`，模型 `yolov5s`，板端 NX-7100-D032-M 实测输出（bus 0.76 + 4×person，C++/Python 结果一致）：

| | 文件 |
|---|---|
| C++ demo 输出 | [test_data/yolov5s_cpp_a2000l.jpg](./test_data/yolov5s_cpp_a2000l.jpg) |
| Python demo 输出 | [test_data/yolov5s_py_a2000l.jpg](./test_data/yolov5s_py_a2000l.jpg) |

复现命令（板上）：

```bash
# C++（Inference 1.0 ms / 164 FPS 级，检出 bus 0.76 + person 0.82/0.78/0.81/0.47）
./build/yolov5_demo -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov5s -o out.jpg
# 输出应与 test_data/yolov5s_cpp_a2000l.jpg 一致

# Python（检出与 C++ 相同的 5 个目标）
cd ../python && python3 pybsnn_demo.py -i ../../test_data/bus.jpg -m ../../model/a2000l/yolov5s -o out.jpg
# 输出应与 test_data/yolov5s_py_a2000l.jpg 一致
```

## 8. 验证标准

从所对应的数据集（COCO val2017）里面随机挑选的 100 张图片。验证的 MAE 和余弦相似度。

- 板端编译包（pybsnn 后端）与上游 ONNX（onnxruntime FP32 参考）逐张量对比；
- 验证指标定义：

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

- 逐张量余弦相似度 ≥ 0.99 判 PASS，模型结果取最差张量；零范数张量无定义，不计 PASS；
- 复现命令见 [evaluator/README.md](./evaluator/README.md)（`evaluator/eval_collect_board.py` 板端采集 + `evaluator/eval_validate.py` PC 参考与 `--compare` 打分）。

实测结果（COCO val2017 随机 100 张，逐张量对比，raw 三头逐头打分）：

| 模型 | 通过张量 | 最低余弦相似度 | 最大 MAE | 结果 |
|---|---|---|---|---|
| `yolov5s` | 3/3 | 0.999990 | 0.010904 | PASS |
| `yolov5m` | 3/3 | 0.999999 | 0.004808 | PASS |
| `yolov5l` | 3/3 | 0.999984 | 0.009218 | PASS |
| `yolov5x` | 3/3 | 0.999986 | 0.009862 | PASS |

## 9. 许可

- **代码/配置/文档**（runtime、conversion、evaluator、tools）：Apache-2.0，见 [LICENSE](./LICENSE)。
- **模型权重**（model/ 编译包及上游 .pt/.onnx）：Ultralytics YOLOv5 以 **AGPL-3.0** 发布，
  编译产物沿用该许可；商用需 Ultralytics 商业授权。
