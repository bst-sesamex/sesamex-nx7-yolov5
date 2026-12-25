#include "image_process.h"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "coco_info.h"

namespace {

constexpr int kNumDetClasses = 80;   // COCO

inline float sigmoidf(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

inline float half_to_float(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03ffu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }

    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float clipf(float v, float lo, float hi)
{
    return std::min(std::max(v, lo), hi);
}

cv::Scalar class_color(int class_id)
{
    const int idx = ((class_id % 256) + 256) % 256;
    const int hue = (idx * 37) % 180;
    cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(hue, 220, 255));
    cv::Mat bgr;
    cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
    const cv::Vec3b v = bgr.at<cv::Vec3b>(0, 0);
    return cv::Scalar(v[0], v[1], v[2]);
}

// Skeleton for COCO 17 keypoints (19 segments, indices into the kpt list).
// Skeleton for COCO 17 keypoints: 19 bones (indices into the 17 kpt list).
const int kSkeleton[][2] = {
    {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12}, {5, 11}, {6, 12},
    {5, 6},   {5, 7},   {6, 8},   {7, 9},   {8, 10},  {1, 2},  {0, 1},
    {0, 2},   {1, 3},   {2, 4},   {3, 5},   {4, 6},
};

} // namespace

// ---------------------------------------------------------------------------
// task auto-detection
// ---------------------------------------------------------------------------
Yolov5Task yolov5_detect_task(const BSNN_MODEL& model)
{
    const auto& attrs = model.GetOutputAttrs();

    // detection packages export exactly three stride heads:
    //   [1, 255, 80, 80] / [1, 255, 40, 40] / [1, 255, 20, 20]
    // Runtimes may report the dims in a permuted order, so compare element
    // counts: 255*80*80 = 1632000 / 255*40*40 = 408000 / 255*20*20 = 102000.
    if (attrs.size() != 3) {
        return Yolov5Task::UNKNOWN;
    }
    auto numel = [](const bsnn_tensor_attr& a) {
        int64_t n = 1;
        for (int i = 0; i < a.dims_size; ++i) {
            n *= a.dims[i];
        }
        return n;
    };
    const int64_t expect[3] = {1632000, 408000, 102000};
    for (int k = 0; k < 3; ++k) {
        if (numel(attrs[k]) != expect[k]) {
            return Yolov5Task::UNKNOWN;
        }
    }
    return Yolov5Task::DETECT;
}

const char* yolov5_task_name(Yolov5Task task)
{
    switch (task) {
        case Yolov5Task::DETECT: return "detect";
        default:                 return "unknown";
    }
}

// ---------------------------------------------------------------------------
// preprocessing
// ---------------------------------------------------------------------------
PreprocessInfo preprocess(const cv::Mat& src, cv::Mat& dst)
{
    const double width  = static_cast<double>(src.cols);
    const double height = static_cast<double>(src.rows);

    const double r = std::min(IMG_WIDTH / width, IMG_HEIGHT / height);

    const int new_w = static_cast<int>(std::lround(width * r));
    const int new_h = static_cast<int>(std::lround(height * r));

    Timer resize_timer;
    resize_timer.reset();
    cv::resize(src, dst, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);
    const double resize_ms = resize_timer.elapsed_micro() / 1000.0;

    const double dw = (IMG_WIDTH - new_w) / 2.0;
    const double dh = (IMG_HEIGHT - new_h) / 2.0;
    const int top    = static_cast<int>(std::lround(dh - 0.1));
    const int bottom = static_cast<int>(std::lround(dh + 0.1));
    const int left   = static_cast<int>(std::lround(dw - 0.1));
    const int right  = static_cast<int>(std::lround(dw + 0.1));

    Timer pad_timer;
    pad_timer.reset();
    cv::copyMakeBorder(dst, dst, top, bottom, left, right, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
    const double pad_ms = pad_timer.elapsed_micro() / 1000.0;

    PreprocessInfo info;
    info.scale_x = 1.0f / static_cast<float>(r);
    info.scale_y = info.scale_x;
    info.pad_x   = static_cast<float>(left);
    info.pad_y   = static_cast<float>(top);
    info.resize_ms = resize_ms;
    info.pad_ms    = pad_ms;
    return info;
}

cv::Mat bgr_to_yuv420(const cv::Mat& bgr)
{
    cv::Mat i420;
    cv::cvtColor(bgr, i420, cv::COLOR_BGR2YUV_I420);
    return i420;
}

PreprocessInfo preprocess_nv12(const cv::Mat& i420, const cv::Size& src_size,
                               size_t input_size, std::vector<uint8_t>& input_buf)
{
    const int src_w = src_size.width;
    const int src_h = src_size.height;

    const int uv_w = src_w / 2;
    const int uv_h = src_h / 2;
    const size_t y_src_bytes  = static_cast<size_t>(src_w) * src_h;
    const size_t uv_src_bytes = static_cast<size_t>(uv_w) * uv_h;

    cv::Mat y_plane(src_h, src_w, CV_8UC1, i420.data);
    cv::Mat u_plane(uv_h, uv_w, CV_8UC1, i420.data + y_src_bytes);
    cv::Mat v_plane(uv_h, uv_w, CV_8UC1, i420.data + y_src_bytes + uv_src_bytes);

    Timer resize_timer;
    resize_timer.reset();

    cv::Mat y_dst, u_dst, v_dst;
    cv::resize(y_plane, y_dst, cv::Size(IMG_WIDTH, IMG_HEIGHT), 0.0, 0.0,
               cv::INTER_LINEAR);
    cv::resize(u_plane, u_dst, cv::Size(IMG_WIDTH / 2, IMG_HEIGHT / 2), 0.0, 0.0,
               cv::INTER_LINEAR);
    cv::resize(v_plane, v_dst, cv::Size(IMG_WIDTH / 2, IMG_HEIGHT / 2), 0.0, 0.0,
               cv::INTER_LINEAR);

    const double resize_ms = resize_timer.elapsed_micro() / 1000.0;

    Timer pack_timer;
    pack_timer.reset();

    const size_t y_bytes  = static_cast<size_t>(IMG_WIDTH) * IMG_HEIGHT;
    const size_t total    = std::max(input_size, y_bytes * 2);
    input_buf.assign(total, 0);

    std::memcpy(input_buf.data(), y_dst.data, y_bytes);

    uint8_t* uv_dst = input_buf.data() + y_bytes;
    for (int row = 0; row < IMG_HEIGHT / 2; ++row) {
        const uint8_t* u = u_dst.ptr<uint8_t>(row);
        const uint8_t* v = v_dst.ptr<uint8_t>(row);
        uint8_t* d = uv_dst + static_cast<size_t>(row) * IMG_WIDTH;
        int col = 0;
        for (; col + 8 <= IMG_WIDTH / 2; col += 8) {
            const uint8x8x2_t uv = {{vld1_u8(u + col), vld1_u8(v + col)}};
            vst2_u8(d + static_cast<size_t>(col) * 2, uv);
        }
        for (; col < IMG_WIDTH / 2; ++col) {
            d[col * 2]     = u[col];
            d[col * 2 + 1] = v[col];
        }
    }

    const double pack_ms = pack_timer.elapsed_micro() / 1000.0;

    PreprocessInfo info;
    info.scale_x = static_cast<float>(src_w) / IMG_WIDTH;
    info.scale_y = static_cast<float>(src_h) / IMG_HEIGHT;
    info.pad_x   = 0.0f;
    info.pad_y   = 0.0f;
    info.resize_ms = resize_ms;
    info.pack_ms   = pack_ms;
    return info;
}

namespace {

static void bgr_to_nchw_fp16(const cv::Mat& bgr, __fp16* dst, int h, int w)
{
    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);
    const float32x4_t vscale = vdupq_n_f32(1.0f / 255.0f);

    for (int y = 0; y < h; ++y) {
        const uint8_t* row = bgr.ptr<uint8_t>(y);
        __fp16* rp = dst + static_cast<size_t>(y) * w;
        __fp16* gp = dst + plane + static_cast<size_t>(y) * w;
        __fp16* bp = dst + 2 * plane + static_cast<size_t>(y) * w;

        int x = 0;
        for (; x + 8 <= w; x += 8) {
            const uint8x8x3_t px = vld3_u8(row + static_cast<size_t>(x) * 3);

            const uint16x8_t b16 = vmovl_u8(px.val[0]);
            const uint16x8_t g16 = vmovl_u8(px.val[1]);
            const uint16x8_t r16 = vmovl_u8(px.val[2]);

            const float32x4_t r_lo = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))), vscale);
            const float32x4_t r_hi = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))), vscale);
            const float32x4_t g_lo = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))), vscale);
            const float32x4_t g_hi = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))), vscale);
            const float32x4_t b_lo = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))), vscale);
            const float32x4_t b_hi = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))), vscale);

            vst1q_f16(rp + x, vcombine_f16(vcvt_f16_f32(r_lo), vcvt_f16_f32(r_hi)));
            vst1q_f16(gp + x, vcombine_f16(vcvt_f16_f32(g_lo), vcvt_f16_f32(g_hi)));
            vst1q_f16(bp + x, vcombine_f16(vcvt_f16_f32(b_lo), vcvt_f16_f32(b_hi)));
        }

        for (; x < w; ++x) {
            const uint8_t* p = row + static_cast<size_t>(x) * 3;
            rp[x] = static_cast<__fp16>(p[2] * (1.0f / 255.0f));
            gp[x] = static_cast<__fp16>(p[1] * (1.0f / 255.0f));
            bp[x] = static_cast<__fp16>(p[0] * (1.0f / 255.0f));
        }
    }
}

} // namespace

bool fill_model_input(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                      std::vector<uint8_t>& input_buf, size_t& input_len)
{
    const int h = IMG_HEIGHT;
    const int w = IMG_WIDTH;

    if (bgr.rows != h || bgr.cols != w || bgr.type() != CV_8UC3) {
        fprintf(stderr, "[yolov5] unexpected preprocessed image: %dx%d type=%d\n",
                bgr.cols, bgr.rows, bgr.type());
        return false;
    }

    bool is_nchw = (attr.dorder == BSNN_TENSOR_NCHW);
    if (attr.dims_size >= 4) {
        if (attr.dims[1] == 3) {
            is_nchw = true;
        } else if (attr.dims[3] == 3) {
            is_nchw = false;
        }
    }

    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);

    if (attr.ctype == BSNN_TENSOR_RGB888 && attr.dtype == BSNN_TENSOR_UINT8) {
        input_len = plane * 3;
        input_buf.resize(input_len);
        cv::Mat rgb(h, w, CV_8UC3, input_buf.data());
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        return true;
    }

    if (attr.dtype == BSNN_TENSOR_FP16 && is_nchw) {
        input_len = plane * 3 * sizeof(__fp16);
        input_buf.resize(input_len);
        bgr_to_nchw_fp16(bgr, reinterpret_cast<__fp16*>(input_buf.data()), h, w);
        return true;
    }

    // Generic fallback: NHWC FP16 / FP32.
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    cv::Mat f32;
    rgb.convertTo(f32, CV_32F, 1.0 / 255.0);

    std::vector<cv::Mat> ch(3);
    cv::split(f32, ch);

    if (attr.dtype == BSNN_TENSOR_FP16) {
        input_len = plane * 3 * sizeof(__fp16);
        input_buf.resize(input_len);
        __fp16* dst = reinterpret_cast<__fp16*>(input_buf.data());

        std::vector<cv::Mat> h16(3);
        for (int c = 0; c < 3; ++c) {
            cv::convertFp16(ch[c], h16[c]);
        }

        for (size_t i = 0; i < plane; ++i) {
            for (int c = 0; c < 3; ++c) {
                dst[i * 3 + c] = reinterpret_cast<const __fp16*>(h16[c].data)[i];
            }
        }
        return true;
    }

    if (attr.dtype == BSNN_TENSOR_FP32) {
        input_len = plane * 3 * sizeof(float);
        input_buf.resize(input_len);
        float* dst = reinterpret_cast<float*>(input_buf.data());

        for (size_t i = 0; i < plane; ++i) {
            for (int c = 0; c < 3; ++c) {
                dst[i * 3 + c] = reinterpret_cast<const float*>(ch[c].data)[i];
            }
        }
        return true;
    }

    fprintf(stderr, "[yolov5] unsupported input dtype: %d (expected FP16)\n",
            static_cast<int>(attr.dtype));
    return false;
}

// ---------------------------------------------------------------------------
// output decode helper
// ---------------------------------------------------------------------------
cv::Mat yolov5_decode_rows(const BSNN_MODEL& model, int out_idx, int attrs_per_row)
{
    const auto& out_attrs = model.GetOutputAttrs();
    const auto& outputs   = model.GetOutputs();

    if (out_idx >= static_cast<int>(out_attrs.size())) {
        return cv::Mat();
    }

    const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outputs[out_idx]);
    if (!mem || !mem->va) {
        return cv::Mat();
    }

    const bsnn_tensor_attr& attr = out_attrs[out_idx];

    int64_t numel = 1;
    for (int i = 0; i < attr.dims_size; ++i) {
        numel *= static_cast<int64_t>(attr.dims[i]);
    }
    if (numel <= 0) {
        numel = static_cast<int64_t>(mem->size) / 2;
    }

    const int rows = static_cast<int>(numel / attrs_per_row);
    if (rows <= 0) {
        return cv::Mat();
    }

    cv::Mat raw(rows, attrs_per_row, CV_32F);

    if (attr.dtype == BSNN_TENSOR_FP16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mem->va);
        for (int r = 0; r < rows; ++r) {
            float* dst = raw.ptr<float>(r);
            const uint16_t* p = src + static_cast<size_t>(r) * attrs_per_row;
            for (int c = 0; c < attrs_per_row; ++c) {
                dst[c] = half_to_float(p[c]);
            }
        }
    } else if (attr.dtype == BSNN_TENSOR_FP32) {
        std::memcpy(raw.data, mem->va,
                    static_cast<size_t>(rows) * attrs_per_row * sizeof(float));
    } else {
        return cv::Mat();
    }

    return raw;
}

// ---------------------------------------------------------------------------
// shared NMS
// ---------------------------------------------------------------------------
static float iou_of(const ObjInfo& a, const ObjInfo& b)
{
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);

    const float w = std::max(0.0f, x2 - x1);
    const float h = std::max(0.0f, y2 - y1);
    const float inter = w * h;
    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    const float uni = area_a + area_b - inter;
    return (uni > 0.0f) ? (inter / uni) : 0.0f;
}

void nms_boxes(std::vector<ObjInfo>& boxes, float iou_threshold)
{
    std::sort(boxes.begin(), boxes.end(),
              [](const ObjInfo& a, const ObjInfo& b) { return a.score > b.score; });

    std::vector<ObjInfo> keep;
    std::vector<bool> removed(boxes.size(), false);

    for (size_t i = 0; i < boxes.size(); ++i) {
        if (removed[i]) {
            continue;
        }
        keep.push_back(boxes[i]);
        for (size_t j = i + 1; j < boxes.size(); ++j) {
            if (removed[j]) {
                continue;
            }
            // class-aware NMS
            if (boxes[j].classId != boxes[i].classId) {
                continue;
            }
            if (iou_of(boxes[i], boxes[j]) > iou_threshold) {
                removed[j] = true;
            }
        }
    }
    boxes.swap(keep);
}

// ---------------------------------------------------------------------------
// det: three raw stride heads + CPU sigmoid/anchor decode + NMS
// Head memory layout (channels-first, same as the exported ONNX):
//   output0 [1, 255, 80, 80] (stride 8)
//   output1 [1, 255, 40, 40] (stride 16)
//   output2 [1, 255, 20, 20] (stride 32)
// 255 = 3 anchors x 85 (4 box + 1 obj + 80 cls, all logits).
// ---------------------------------------------------------------------------
static const float kAnchors[9][2] = {
    {10, 13}, {16, 30}, {33, 23},      // P3/8
    {30, 61}, {62, 45}, {59, 119},     // P4/16
    {116, 90}, {156, 198}, {373, 326}  // P5/32
};

static float gConfThreshold = CONF_THRESHOLD;

static void yolov5_decode_head(const uint16_t* src, int side, int head_idx,
                               float stride, std::vector<ObjInfo>& out)
{
    const int na = 3;
    const int nc = 5 + kNumDetClasses;      // 85
    const size_t plane = static_cast<size_t>(side) * side;

    // grid coordinates shared by all anchors
    std::vector<float> gx(plane), gy(plane);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            gx[static_cast<size_t>(y) * side + x] = static_cast<float>(x);
            gy[static_cast<size_t>(y) * side + x] = static_cast<float>(y);
        }
    }

    // layout is [3][85][side][side]: channel c of anchor a starts at
    // src + (a * nc + c) * plane
    for (int a = 0; a < na; ++a) {
        const uint16_t* p_xy = src + static_cast<size_t>(a * nc + 0) * plane;
        const uint16_t* p_wh = src + static_cast<size_t>(a * nc + 2) * plane;
        const uint16_t* p_obj = src + static_cast<size_t>(a * nc + 4) * plane;
        const uint16_t* p_cls = src + static_cast<size_t>(a * nc + 5) * plane;

        for (int i = 0; i < static_cast<int>(plane); ++i) {
            float best_score = 0.0f;
            int best_cls = 0;
            for (int c = 0; c < kNumDetClasses; ++c) {
                const float s =
                    sigmoidf(half_to_float(p_cls[static_cast<size_t>(c) * plane + i]));
                if (s > best_score) {
                    best_score = s;
                    best_cls = c;
                }
            }
            const float obj = sigmoidf(half_to_float(p_obj[i]));
            const float score = obj * best_score;
            if (!(score >= gConfThreshold)) {
                continue;
            }

            // v7.0 Detect.decode (models/yolo.py L73-76): the grid carries a
            // -0.5 offset and anchors are pixel units (anchor_grid in
            // _make_grid is self.anchors * self.stride) — no extra stride on wh.
            const float cx = (sigmoidf(half_to_float(p_xy[i])) * 2.0f
                              + gx[i] - 0.5f) * stride;
            const float cy = (sigmoidf(half_to_float(p_xy[plane + i])) * 2.0f
                              + gy[i] - 0.5f) * stride;
            const float bw = sigmoidf(half_to_float(p_wh[i]));
            const float bh = sigmoidf(half_to_float(p_wh[plane + i]));
            const float w = bw * bw * 4.0f * kAnchors[head_idx * 3 + a][0];
            const float h = bh * bh * 4.0f * kAnchors[head_idx * 3 + a][1];

            ObjInfo o;
            o.classId = best_cls;
            o.score = score;
            o.x1 = cx - w * 0.5f;
            o.y1 = cy - h * 0.5f;
            o.x2 = cx + w * 0.5f;
            o.y2 = cy + h * 0.5f;
            o.area = w * h;
            out.push_back(o);
        }
    }
}

void yolov5_det_postprocess(const BSNN_MODEL& model, const PreprocessInfo& geom,
                            const cv::Size& orig_size, float conf_threshold,
                            float iou_threshold, std::vector<ObjInfo>& det_objs)
{
    det_objs.clear();
    gConfThreshold = conf_threshold;

    const auto& out_attrs = model.GetOutputAttrs();
    const auto& outputs   = model.GetOutputs();
    if (out_attrs.size() != 3) {
        fprintf(stderr, "[yolov5] expected 3 outputs, got %zu\n", out_attrs.size());
        return;
    }

    std::vector<ObjInfo> cands;
    cands.reserve(4096);

    const int sides[3] = {80, 40, 20};
    const float strides[3] = {8.0f, 16.0f, 32.0f};

    for (int k = 0; k < 3; ++k) {
        const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outputs[k]);
        if (!mem || !mem->va) {
            return;
        }
        const bsnn_tensor_attr& attr = out_attrs[k];
        if (attr.dtype == BSNN_TENSOR_FP16) {
            yolov5_decode_head(reinterpret_cast<const uint16_t*>(mem->va),
                               sides[k], k, strides[k], cands);
        } else {
            fprintf(stderr, "[yolov5] det unsupported dtype %d\n",
                    static_cast<int>(attr.dtype));
            return;
        }
    }

    // letterbox inverse + clip (boxes are cx,cy,w,h in model space)
    const float img_w = static_cast<float>(orig_size.width);
    const float img_h = static_cast<float>(orig_size.height);
    const float scale_x = (geom.scale_x > 0.0f) ? geom.scale_x : 1.0f;
    const float scale_y = (geom.scale_y > 0.0f) ? geom.scale_y : 1.0f;
    const float pad_x = geom.pad_x;
    const float pad_y = geom.pad_y;

    std::vector<ObjInfo> keepc;
    keepc.reserve(cands.size());
    for (auto& o : cands) {
        const float cx = (o.x1 + o.x2) * 0.5f;
        const float cy = (o.y1 + o.y2) * 0.5f;
        const float w  = o.x2 - o.x1;
        const float h  = o.y2 - o.y1;
        float x1 = (cx - w * 0.5f - pad_x) * scale_x;
        float y1 = (cy - h * 0.5f - pad_y) * scale_y;
        float x2 = (cx + w * 0.5f - pad_x) * scale_x;
        float y2 = (cy + h * 0.5f - pad_y) * scale_y;
        o.x1 = clipf(x1, 0.0f, img_w - 1.0f);
        o.y1 = clipf(y1, 0.0f, img_h - 1.0f);
        o.x2 = clipf(x2, 0.0f, img_w - 1.0f);
        o.y2 = clipf(y2, 0.0f, img_h - 1.0f);
        if (o.x2 - o.x1 < 1.0f || o.y2 - o.y1 < 1.0f) {
            continue;
        }
        o.area = (o.x2 - o.x1) * (o.y2 - o.y1);
        keepc.push_back(o);
    }

    nms_boxes(keepc, iou_threshold);
    det_objs = std::move(keepc);
}

// ---------------------------------------------------------------------------
// drawing
// ---------------------------------------------------------------------------
std::string class_name(int class_id)
{
    if (class_id >= 0 && class_id < kNumDetClasses) {
        return coco_classes[class_id + 1]; // skip "__background__"
    }
    return std::to_string(class_id);
}


void draw_bboxes(cv::Mat& img, const std::vector<ObjInfo>& result)
{
    const int thickness =
        std::max(1, static_cast<int>(std::lround(std::min(img.rows, img.cols) / 400.0)));
    const double font_scale = 0.55;

    for (const auto& obj : result) {
        const cv::Scalar color = class_color(obj.classId);

        int x1 = static_cast<int>(std::lround(obj.x1));
        int y1 = static_cast<int>(std::lround(obj.y1));
        int x2 = static_cast<int>(std::lround(obj.x2));
        int y2 = static_cast<int>(std::lround(obj.y2));

        x1 = std::min(std::max(x1, 0), img.cols - 1);
        x2 = std::min(std::max(x2, 0), img.cols - 1);
        y1 = std::min(std::max(y1, 0), img.rows - 1);
        y2 = std::min(std::max(y2, 0), img.rows - 1);

        cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), color, thickness,
                      cv::LINE_AA);

        char label[128];
        std::snprintf(label, sizeof(label), "%s %.2f", class_name(obj.classId).c_str(),
                      static_cast<double>(obj.score));

        int base = 0;
        const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                            font_scale, 1, &base);
        const int ty = (y1 - ts.height - 4 > 0) ? (y1 - ts.height - 4)
                                                : (y1 + ts.height + 4);

        cv::rectangle(img, cv::Point(x1, ty - ts.height - 4),
                      cv::Point(x1 + ts.width + 6, ty + base), color, cv::FILLED);
        cv::putText(img, label, cv::Point(x1 + 3, ty - 2), cv::FONT_HERSHEY_SIMPLEX,
                    font_scale, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}
