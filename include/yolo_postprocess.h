#pragma once

// yolo_postprocess.h
// Post-processing pipeline for YOLO11n raw TRT output.
//
// Network output layout: [batch, 84, 8400]  (channel-first / NCHW)
//   channels 0-3  : cx, cy, w, h  (pixel coords in 640×640 input space,
//                                   already decoded by the Detect head)
//   channels 4-83 : class scores  (80 COCO classes, no separate objectness)
//   anchors 8400  : 80×80 + 40×40 + 20×20 = 6400+1600+400

#include <vector>

// ── Constants ─────────────────────────────────────────────────────────────────
static constexpr int   YOLO_NUM_CLASSES = 80;
static constexpr int   YOLO_NUM_ANCHORS = 8400;   // fixed for 640×640 input
static constexpr int   YOLO_OUTPUT_CH   = 4 + YOLO_NUM_CLASSES; // 84
static constexpr float YOLO_INPUT_SIZE  = 640.f;

// ── Detection ─────────────────────────────────────────────────────────────────
struct Detection {
    float x1, y1, x2, y2;  // pixel coords in [0, 640] input space
    float confidence;       // max class score (anchor-free: no objectness term)
    int   class_id;
};

// ── yolo_postprocess ──────────────────────────────────────────────────────────
// Process one batch item.
//
// output_ptr : pointer to the start of this batch item's output data,
//              i.e. &host_output[b * 84 * 8400].
//              Layout: output_ptr[channel * 8400 + anchor_idx]
//
// Returns the final kept detections after confidence filtering + NMS.
std::vector<Detection> yolo_postprocess(
    const float* output_ptr,
    float        conf_thresh = 0.25f,
    float        iou_thresh  = 0.45f);
