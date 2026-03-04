// yolo_postprocess.cpp
// Confidence filtering + greedy per-class NMS for YOLO11n [B, 84, 8400] output.

#include "yolo_postprocess.h"

#include <algorithm>
#include <cmath>
#include <vector>

// ── IoU ───────────────────────────────────────────────────────────────────────
static float iou(const Detection& a, const Detection& b) noexcept
{
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);

    const float iw = std::max(0.f, ix2 - ix1);
    const float ih = std::max(0.f, iy2 - iy1);
    const float inter = iw * ih;

    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);

    return inter / (area_a + area_b - inter + 1e-6f);
}

// ── yolo_postprocess ──────────────────────────────────────────────────────────
std::vector<Detection> yolo_postprocess(const float* output_ptr,
                                        float conf_thresh,
                                        float iou_thresh)
{
    // ── Step 1: Confidence filtering ─────────────────────────────────────────
    // NCHW access: element at channel c, anchor a → output_ptr[c*8400 + a]
    // 2.69 MB fits in L3 cache; direct channel-first access is fast enough.

    std::vector<Detection> candidates;
    candidates.reserve(256);

    for (int a = 0; a < YOLO_NUM_ANCHORS; ++a) {

        // YOLO11 Anchor-Free: NO separate objectness score.
        // confidence = max(class_scores[0..79])  directly.
        float best_score = 0.f;
        int   best_class = -1;
        for (int c = 0; c < YOLO_NUM_CLASSES; ++c) {
            const float s = output_ptr[(4 + c) * YOLO_NUM_ANCHORS + a];
            if (s > best_score) { best_score = s; best_class = c; }
        }

        if (best_score < conf_thresh) continue;

        // Bbox already decoded (cx,cy,w,h in pixel space) by Detect head in ONNX.
        const float cx = output_ptr[0 * YOLO_NUM_ANCHORS + a];
        const float cy = output_ptr[1 * YOLO_NUM_ANCHORS + a];
        const float w  = output_ptr[2 * YOLO_NUM_ANCHORS + a];
        const float h  = output_ptr[3 * YOLO_NUM_ANCHORS + a];

        const float x1 = std::max(0.f,                cx - w * 0.5f);
        const float y1 = std::max(0.f,                cy - h * 0.5f);
        const float x2 = std::min(YOLO_INPUT_SIZE,    cx + w * 0.5f);
        const float y2 = std::min(YOLO_INPUT_SIZE,    cy + h * 0.5f);

        if (x2 <= x1 || y2 <= y1) continue;   // degenerate box

        candidates.push_back({x1, y1, x2, y2, best_score, best_class});
    }

    if (candidates.empty()) return {};

    // ── Step 2: Sort by confidence descending ────────────────────────────────
    std::sort(candidates.begin(), candidates.end(),
              [](const Detection& a, const Detection& b) {
                  return a.confidence > b.confidence;
              });

    // ── Step 3: Greedy per-class NMS ─────────────────────────────────────────
    // Per-class: only suppress boxes of the same class.
    // O(N²) on N candidates; with conf filtering N < 100 → trivial cost.

    const int N = static_cast<int>(candidates.size());
    std::vector<bool> suppressed(N, false);
    std::vector<Detection> kept;
    kept.reserve(N);

    for (int i = 0; i < N; ++i) {
        if (suppressed[i]) continue;
        kept.push_back(candidates[i]);
        for (int j = i + 1; j < N; ++j) {
            if (suppressed[j]) continue;
            if (candidates[i].class_id != candidates[j].class_id) continue;
            if (iou(candidates[i], candidates[j]) > iou_thresh)
                suppressed[j] = true;
        }
    }

    return kept;
}
