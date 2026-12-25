#ifndef __IMAGE_PROCESS_H__
#define __IMAGE_PROCESS_H__

#include <cstdint>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "bsnn.h"
#include "bsnn_model_load.h"
#include "zutils.h"

#define IMG_WIDTH  640
#define IMG_HEIGHT 640

// ---------------------------------------------------------------------------
// YOLOv5 v7.0 raw three-head export (sigmoid/anchor decode on CPU):
//   output0 [1, 255, 80, 80]  stride 8
//   output1 [1, 255, 40, 40]  stride 16
//   output2 [1, 255, 20, 20]  stride 32
//   255 = 3 anchors x 85 (4 box + 1 obj + 80 cls, all logits)
// ---------------------------------------------------------------------------
#define YOLO5_NUM_CLASSES     80
#define CONF_THRESHOLD 0.25f
#define NMS_THRESHOLD  0.45f

// Task kind, auto-detected from the output tensor shapes.
enum class Yolov5Task {
    DETECT,
    UNKNOWN,
};

Yolov5Task yolov5_detect_task(const BSNN_MODEL& model);
const char* yolov5_task_name(Yolov5Task task);

// Geometry + timing of the input preprocessing pipeline.
// Model-space -> original-image mapping:  orig = (model - pad) * scale
struct PreprocessInfo {
    float scale_x = 1.0f;
    float scale_y = 1.0f;
    float pad_x   = 0.0f;
    float pad_y   = 0.0f;

    double resize_ms = 0.0;
    double pad_ms   = 0.0;
    double pack_ms  = 0.0;
};

// Letterbox path: resize + 114 padding to 640x640, BGR in / BGR out.
PreprocessInfo preprocess(const cv::Mat& src, cv::Mat& dst);

// Full-resolution BGR -> YUV420(I420) — only for building camera-like test data.
cv::Mat bgr_to_yuv420(const cv::Mat& bgr);

// NV12 path: resize Y/UV planes directly (stretch) + pack NV12 buffer.
PreprocessInfo preprocess_nv12(const cv::Mat& i420, const cv::Size& src_size,
                               size_t input_size, std::vector<uint8_t>& input_buf);

// Fill the model input buffer from the letterboxed BGR image, following the
// runtime tensor attributes (FP16 NCHW / RGB888 / FP32 ...).
bool fill_model_input(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                      std::vector<uint8_t>& input_buf, size_t& input_len);

// det: three raw stride heads + CPU sigmoid/anchor decode + NMS
void yolov5_det_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                            const cv::Size& orig_size, float conf_threshold,
                            float iou_threshold, std::vector<ObjInfo>& det_objs);

// Common NMS (axis-aligned boxes).
void nms_boxes(std::vector<ObjInfo>& boxes, float iou_threshold);

void draw_bboxes(cv::Mat& img, const std::vector<ObjInfo>& result);

std::string class_name(int class_id);           // COCO 80

#endif
