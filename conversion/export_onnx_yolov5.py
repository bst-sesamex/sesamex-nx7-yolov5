#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export YOLOv5 v7.0 official .pt checkpoints to ONNX (raw three-head output).

Uses the ultralytics/yolov5 v7.0 tag source code to load the checkpoints
(the checkpoints store the full model object, so the matching repo code is
required on sys.path). Detect.export is bypassed with a monkeypatched
forward that returns the three raw conv outputs before anchor decoding, so
sigmoid / anchor decode / NMS all run on the deployment CPU:

  output0 [1,3,80,80,85]   (stride 8)   5 box(cx,cy,w,obj) + 80 cls per anchor
  output1 [1,3,40,40,85]   (stride 16)
  output2 [1,3,20,20,85]   (stride 32)
  last dim: 4 box(cx,cy,w,h) + 1 obj + 80 class scores (sigmoid applied on CPU)

Usage:
    python export_onnx_yolov5.py                    # all of s/m/l/x
    python export_onnx_yolov5.py --sizes s l        # subset
    python export_onnx_yolov5.py --pt-dir assets/pt --out-dir assets/onnx

Environment: torch, onnx (the yolov5 v7.0 repo itself is only needed for
checkpoint loading; clone it and point --yolov5-code at it).
"""
import argparse
import os
import sys
import types

import torch

SIZES = ["s", "m", "l", "x"]


def export_one(size, pt_dir, out_dir, y5_code):
    sys.path.insert(0, y5_code)
    pt = os.path.join(pt_dir, f"yolov5{size}.pt")
    ck = torch.load(pt, map_location="cpu", weights_only=False)
    m = ck["model"].float().eval()  # checkpoints store fp16 weights
    for p in m.parameters():
        p.requires_grad = False

    # Raw three-head export: run only the Detect convs, skip view+permute and
    # the sigmoid/anchor decode (v7.0 Detect.forward folds all of that).
    head = m.model[-1]

    def forward_raw(self, xx):
        return tuple(self.m[i](xx[i]) for i in range(self.nl))

    head.forward = types.MethodType(forward_raw, head)

    x = torch.randn(1, 3, 640, 640)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"yolov5{size}.onnx")
    torch.onnx.export(
        m, x, out,
        opset_version=17,
        input_names=["images"],
        output_names=["output0", "output1", "output2"],
        do_constant_folding=True,
    )
    print("exported", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    ap.add_argument("--pt-dir", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "assets", "pt"))
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "assets", "onnx"))
    ap.add_argument("--yolov5-code", default="/tmp/yolov5-code",
                    help="path to the ultralytics/yolov5 v7.0 checkout")
    args = ap.parse_args()

    for s in args.sizes:
        export_one(s, args.pt_dir, args.out_dir, args.yolov5_code)


if __name__ == "__main__":
    main()
