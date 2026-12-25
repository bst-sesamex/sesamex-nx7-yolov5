#!/usr/bin/env python3
"""YOLOv5 v7.0 detection demo on BST NX-7100-D032-L (BSNN runtime via ctypes).

The compiled packages are the raw three-head export; sigmoid / anchor decode
/ NMS run here on CPU:

  output0 [1,3,80,80,85]  stride 8
  output1 [1,3,40,40,85]  stride 16
  output2 [1,3,20,20,85]  stride 32
  last dim: 4 box(cx,cy,w,h) + 1 obj + 80 class scores (logits)

Usage (on the board):
    python3 pybsnn_demo.py -i bus.jpg -m /path/to/yolov5s
    python3 pybsnn_demo.py -i bus.jpg -m /path/to/yolov5s --loop 100
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bsnn_runtime import (BSNNModel, BSNN_TENSOR_FP16, BSNN_TENSOR_FP32,
                          BSNN_TENSOR_NCHW, BSNN_TENSOR_NHWC)

IMG_W = IMG_H = 640
NUM_CLASSES = 80
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45

# v7.0 anchor table (same for s/m/l/x): 3 anchors per stride
ANCHORS = np.array(
    [[10, 13], [16, 30], [33, 23],          # P3/8
     [30, 61], [62, 45], [59, 119],         # P4/16
     [116, 90], [156, 198], [373, 326]],    # P5/32
    dtype=np.float32)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "coco_names.txt")) as f:
    COCO_NAMES = [line.strip() for line in f if line.strip()]


def class_color(cid):
    rng = np.random.RandomState(cid * 37 + 7)
    return tuple(int(c) for c in rng.randint(60, 255, 3))


def nms(boxes, scores, iou_thr):
    """boxes: [N, 4] x1y1x2y2. returns kept indices."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


# ------------------------------- runtime -----------------------------------
class Yolov5Demo(object):
    def __init__(self, model_path, conf=CONF_THRESHOLD, iou=NMS_THRESHOLD):
        self.model = BSNNModel(model_path)
        self.conf = conf
        self.iou = iou
        self.img_size = self._detect_size()
        for a in self.model.in_attrs:
            print(f"[yolov5] input  {a}")
        for a in self.model.out_attrs:
            print(f"[yolov5] output {a}")

    def close(self):
        if self.model is not None:
            self.model.close()
            self.model = None

    def _detect_size(self):
        dims = self.model.in_attrs[0].dims
        hw = [d for d in dims if d not in (1, 3)]
        return hw[0] if hw else IMG_W

    # input construction from the runtime attr (FP16 NCHW for FP16 compile)
    def preprocess(self, img_bgr):
        sz = self.img_size
        ih, iw = img_bgr.shape[:2]
        r = min(sz / ih, sz / iw)
        nh, nw = int(round(ih * r)), int(round(iw * r))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        top, left = (sz - nh) // 2, (sz - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        nchw = rgb.transpose(2, 0, 1)[None]  # [1,3,S,S]
        return (nchw.astype(np.float16).tobytes(), r, left, top)

    def outputs_as_float(self, outs):
        arrs = []
        for i, o in enumerate(outs):
            attr = self.model.out_attrs[i]
            dt = np.float16 if attr.dtype == BSNN_TENSOR_FP16 else np.float32
            arrs.append(np.frombuffer(o, dtype=dt).astype(np.float32))
        return arrs

    def run(self, image_path, loop=1):
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(image_path)
        data, gain, pad_x, pad_y = self.preprocess(img)

        t0 = time.perf_counter()
        outs = self.model.inference([data])
        infer_ms = (time.perf_counter() - t0) * 1000.0
        print(f"-> bsnn model inference time : {infer_ms:.3f} ms "
              f"({1000.0 / infer_ms:.2f} FPS)")

        arrs = self.outputs_as_float(outs)
        ih, iw = img.shape[:2]
        objs = self._decode(arrs, gain, pad_x, pad_y, iw, ih)
        self._draw(img, objs)
        for o in objs:
            print(f"  - {COCO_NAMES[o['class_id']]} {o['score']:.3f} "
                  f"box={[int(v) for v in o['box']]}")
        return img

    # ------------------------------ decode ---------------------------------
    def _decode(self, arrs, gain, pad_x, pad_y, iw, ih):
        """Merge the three stride heads, sigmoid + anchor decode + NMS.

        Head memory layout (same as the exported ONNX): [1, 3, 85, s, s]
        with dim0 = anchor index. col 0..1 xy (grid units), 2..3 wh (anchor
        units), 4 obj, 5..84 class scores (all logits, sigmoid on CPU).
        """
        preds = []
        for head_idx, arr in enumerate(arrs):
            na, nc = 3, NUM_CLASSES + 5
            side = int(round((arr.size / (na * nc)) ** 0.5))
            a = arr.reshape(na, nc, side, side)
            stride = self.img_size // side
            sig = 1.0 / (1.0 + np.exp(-a))
            gy, gx = np.meshgrid(np.arange(side, dtype=np.float32),
                                 np.arange(side, dtype=np.float32),
                                 indexing="ij")
            # v7.0 Detect.decode (models/yolo.py L73-76): grid carries a -0.5
            # offset (_make_grid), anchors are pixel units (anchor_grid in
            # _make_grid is self.anchors * self.stride, i.e. the table below
            # is already in pixels) and wh gets no extra stride factor.
            gx = np.broadcast_to(gx, (na, side, side)) - 0.5
            gy = np.broadcast_to(gy, (na, side, side)) - 0.5
            cx = (sig[:, 0] * 2.0 + gx) * stride
            cy = (sig[:, 1] * 2.0 + gy) * stride
            anc = ANCHORS[head_idx * 3:(head_idx + 1) * 3]
            w = (sig[:, 2] * 2.0) ** 2 * anc[:, 0, None, None]
            h = (sig[:, 3] * 2.0) ** 2 * anc[:, 1, None, None]
            conf = sig[:, 4:5] * sig[:, 5:]
            cls_ids = conf.argmax(1)
            confs = conf.max(1)
            preds.append((np.stack([cx, cy, w, h], -1).reshape(-1, 4),
                          cls_ids.reshape(-1), confs.reshape(-1)))

        boxes = np.concatenate([p[0] for p in preds])
        cls_ids = np.concatenate([p[1] for p in preds])
        confs = np.concatenate([p[2] for p in preds])
        m = confs >= self.conf
        boxes, cls_ids, confs = boxes[m], cls_ids[m], confs[m]

        out = np.empty((len(boxes), 4), dtype=np.float32)
        if len(boxes):
            cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
            out[:, 0] = (cx - w / 2 - pad_x) / gain
            out[:, 1] = (cy - h / 2 - pad_y) / gain
            out[:, 2] = (cx + w / 2 - pad_x) / gain
            out[:, 3] = (cy + h / 2 - pad_y) / gain
            out[:, 0::2] = np.clip(out[:, 0::2], 0, iw - 1)
            out[:, 1::2] = np.clip(out[:, 1::2], 0, ih - 1)
        keep = nms(out, confs, self.iou)
        objs = [{"class_id": int(cls_ids[i]), "score": float(confs[i]),
                 "box": out[i]} for i in keep]
        objs.sort(key=lambda o: -o["score"])
        return objs

    # ------------------------------ drawing --------------------------------
    @staticmethod
    def _draw(img, objs):
        for o in objs:
            c = class_color(o["class_id"])
            x1, y1, x2, y2 = [int(v) for v in o["box"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            cv2.putText(img, f"{COCO_NAMES[o['class_id']]} {o['score']:.2f}",
                        (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)


def resolve_default_model():
    cand = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "../../model/a2000l/yolov5s"))
    return cand if os.path.isdir(cand) else "./yolov5s"


def main():
    ap = argparse.ArgumentParser(description="YOLOv5 A2000 python demo")
    ap.add_argument("-i", "--image", default=None, help="default: ../../test_data/bus.jpg")
    ap.add_argument("-m", "--model", default=None, help="default: the yolov5s package")
    ap.add_argument("-o", "--output", default="./pybsnn_result.jpg")
    ap.add_argument("--conf", type=float, default=CONF_THRESHOLD)
    ap.add_argument("--iou", type=float, default=NMS_THRESHOLD)
    ap.add_argument("--loop", type=int, default=1,
                    help="inference repetitions for timing")
    args = ap.parse_args()

    if args.image is None:
        cand = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "../../test_data/bus.jpg"))
        args.image = cand if os.path.isfile(cand) else "./bus.jpg"
    if args.model is None:
        args.model = resolve_default_model()
    print(f"[Info] model: {args.model}")

    demo = Yolov5Demo(args.model, args.conf, args.iou)
    try:
        for _ in range(max(1, args.loop)):
            img = demo.run(args.image)
        if args.output and img is not None:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            cv2.imwrite(args.output, img)
            print(f"-> Saved result to {args.output}")
        print("SUCCESS")
    finally:
        demo.close()


if __name__ == "__main__":
    main()
