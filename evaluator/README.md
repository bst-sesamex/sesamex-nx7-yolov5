[English](./README_en.md) | 简体中文

# evaluator — 精度验证

> 对板端编译包与上游 ONNX 做逐张量对比，指标为 MAE 与余弦相似度。

## 验证标准

从 COCO val2017 随机挑选 100 张图片，板端编译包与上游 ONNX FP32 参考逐张量对比（raw 三头逐头打分）。

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

> 逐张量余弦相似度 ≥ 0.99 判 PASS，模型结果取最差张量；零范数张量无定义，不计 PASS。

## 实测结果

| 模型 | 通过张量 | 最低余弦相似度 | 最大 MAE | 结果 |
|---|---|---|---|---|
| `yolov5s` | 3/3 | 0.999990 | 0.010904 | PASS |
| `yolov5m` | 3/3 | 0.999999 | 0.004808 | PASS |
| `yolov5l` | 3/3 | 0.999984 | 0.009218 | PASS |
| `yolov5x` | 3/3 | 0.999986 | 0.009862 | PASS |

> 测试条件：NX-7100-D032-L，COCO val2017 随机 100 张（seed 0）。

## 使用方法

两个脚本分工：`eval_collect_board.py` 在**板端**跑编译包存原始输出；`eval_validate.py` 在 **PC** 跑 ONNX 参考并打分。

```bash
# 1. 板端：对 100 张 COCO val2017 图跑编译包并保存原始输出
python3 eval_collect_board.py \
    --model ../model/a2000l/yolov5s --task det \
    --images /data/coco/val2017 --limit 100 --seed 0 \
    --save-out raw_yolov5s.npz

# 2. PC：同批图片走上游 ONNX FP32 参考
python3 eval_validate.py --backend onnx \
    --model ../conversion/assets/onnx/yolov5s.onnx --task det \
    --images /path/to/coco/val2017 --limit 100 --seed 0 \
    --save-out raw_onnx_yolov5s.npz

# 3. 打分（PC 上）
python3 eval_validate.py --compare raw_onnx_yolov5s.npz raw_yolov5s.npz
```

> 图片选取由目录与 `--seed` 决定，默认 0；两个后端用相同 `--images` 和 `--seed` 保证图片集一致。
> det 预处理：letterbox 640 RGB/255；三个 raw 头按 `[3,85,side,side]` 直接对比原始输出。

## 预处理/后处理一致性

- PC 参考（onnxruntime）与板端使用**完全相同的** letterbox 预处理与图片顺序；
- 对比的是**模型原始输出**（raw 三头），不含 decode/NMS，因此指标只反映编译精度本身。
