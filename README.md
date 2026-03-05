<div align="center">

# 🚀 TensorRT Multi-Precision Inference Framework

### 基于 TensorRT 10 的多精度端侧推理 C++ 框架

FP32 / FP16 / INT8 三精度量化部署 · ResNet18 & YOLO11n 全链路验证 · RTX 5070 Ti 实测

[![TensorRT](https://img.shields.io/badge/TensorRT-10.15.1-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/tensorrt)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![C++](https://img.shields.io/badge/C++-17-00599C?logo=cplusplus&logoColor=white)](https://isocpp.org/)
[![CMake](https://img.shields.io/badge/CMake-3.18+-064F8C?logo=cmake&logoColor=white)](https://cmake.org/)
[![GPU](https://img.shields.io/badge/GPU-RTX_5070_Ti_SM_12.0-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

</div>

---

## 📖 项目简介

本项目从零搭建了一套完整的 **TensorRT 10 C++ 量化推理工程**，覆盖从 ONNX 模型导出、三精度 engine 编译、INT8 PTQ 校准，到 CUDA 精确计时基准测试的完整链路，全部代码基于 TRT 10 最新 API 实现，无任何第三方推理封装库依赖。

| 验证主线 | 模型 | 任务 | 关键结论 |
| :---: | :---: | :---: | :--- |
| 分类 | ResNet18 (45 MB) | 建立工程框架与方法论 | INT8 B=8 吞吐 **14,932 img/s**，较 FP32 加速 **2.91×** |
| 检测 | YOLO11n (10.9 MB ONNX) | Anchor-free 检测全链路 | FP16 B=4 综合最优 **635 img/s**，后处理成为瓶颈 |

---

## 📊 核心性能数据

### ResNet18 — 三精度终极性能矩阵（RTX 5070 Ti）

| 精度 | Engine 大小 | B=1 延迟 | B=1 吞吐 | B=8 延迟 | B=8 吞吐 | B=1 加速比 | B=8 加速比 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 | 45.0 MB | 0.756 ms | 1,323 img/s | 1.560 ms | 5,128 img/s | 1.00× | 1.00× |
| FP16 | 23.0 MB | **0.312 ms** | **3,208 img/s** | 0.665 ms | 12,021 img/s | **2.42×** | 2.35× |
| INT8 | 11.7 MB | 0.747 ms | 1,338 img/s | **0.536 ms** | **14,932 img/s** | 1.01× | **2.91×** |

> 🔥 **INT8 模型体积 11.7 MB vs FP32 45 MB → 压缩率 74%，Batch=8 吞吐量翻近 3 倍。**

### YOLO11n — 640×640 三精度端到端矩阵（RTX 5070 Ti）

Engine 大小：FP32 12.2 MB / FP16 7.0 MB / INT8 5.4 MB　｜　E2E 含 D2H + C++ NMS

| 精度 | B=1 GPU | B=1 E2E | B=4 GPU | B=4 E2E | B=4 吞吐 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 | 2.93 ms | 4.02 ms | 3.11 ms | 7.23 ms | 553 img/s |
| **FP16** | 3.43 ms | 4.56 ms | **2.33 ms** | **6.29 ms** | **635 img/s** |
| INT8 | 3.50 ms | 4.57 ms | 3.56 ms | 7.44 ms | 537 img/s |

> 💡 FP16 B=4 在 GPU 推理和端到端延迟上双项夺冠，是 YOLO11n 部署的推荐精度。

---

## 🏗️ 架构概览

```
tensorrt_quant_project/
├── CMakeLists.txt                  # 9 个独立 CMake target，精细化编译选项
├── include/
│   ├── trt_utils.h                 # header-only 公共工具 (Logger / TrtPtr / IO)
│   ├── calibrator.h                # ResNet PTQ 校准器声明
│   ├── yolo_calibrator.h           # YOLO PTQ 校准器声明
│   └── yolo_postprocess.h          # Detection 结构体 + NMS 接口
├── src/
│   ├── build_engine.cpp            # ResNet18 FP32 engine builder
│   ├── build_engine_fp16.cpp       # ResNet18 FP16 engine builder
│   ├── build_engine_int8.cpp       # ResNet18 INT8 PTQ engine builder
│   ├── calibrator.cpp              # IInt8EntropyCalibrator2 实现
│   ├── infer_engine.cpp            # ResNet18 推理基准（CUDA Events 计时）
│   ├── build_yolo_engine.cpp       # YOLO11n FP32 engine builder
│   ├── build_yolo_engine_fp16.cpp  # YOLO11n FP16 engine builder
│   ├── build_yolo_engine_int8.cpp  # YOLO11n INT8 PTQ engine builder
│   ├── yolo_calibrator.cpp         # YOLO PTQ 校准器实现
│   ├── infer_yolo.cpp              # YOLO 推理 + 后处理分离基准
│   └── yolo_postprocess.cpp        # 置信度过滤 + 贪心 Per-class NMS
└── scripts/
    ├── export_resnet.py            # ResNet18 → ONNX (dynamo=False)
    └── export_yolo.py              # YOLO11n → ONNX (dynamic=True, nms=False)
```

### TensorRT 10 关键 API 变化

| 旧 API (TRT ≤ 9) | 新 API (TRT 10) | 说明 |
| :--- | :--- | :--- |
| `kEXPLICIT_BATCH` flag | `createNetworkV2(0)` | Explicit batch 成为默认 |
| `setMaxWorkspaceSize()` | `setMemoryPoolLimit(kWORKSPACE, ...)` | 统一内存池管理 |
| `obj->destroy()` | `delete obj` / `unique_ptr` | 标准 C++ 析构 |
| `enqueueV2()` | `enqueueV3()` | 推理入队新接口 |

### INT8 PTQ 校准器设计

```
ResNetCalibrator / YoloCalibrator  (IInt8EntropyCalibrator2)
├── getBatchSize()           →  告知 TRT 每次校准的 batch 大小
├── getBatch()               →  生成合成数据（U[0,1] → ImageNet 归一化）并上传 GPU
├── readCalibrationCache()   →  读取已有 .cache，命中则跳过 512 次前向
└── writeCalibrationCache()  →  校准完成后落盘 scale factor 表
```

> 合成数据采用固定种子（seed=42）+ ImageNet 均值/标准差归一化，值域 ≈ \[-2.5, 2.5\]，与真实推理分布吻合，可完整复现。

---

## 💡 深度思考：三个值得关注的现象

### 现象一：Latency-bound vs Compute-bound 的精度选择分野

> INT8 在 batch=1 几乎没有加速（1,338 vs 1,323 img/s），在 batch=8 却达到 **2.91×**——这不是巧合，而是硬件行为的必然结果。
>
> - **Batch=1（Latency-bound）**：GPU 算力未饱和，瓶颈在 memory access latency。INT8 减少了参数体积，但 kernel launch、数据搬运的固定开销主导了延迟，收益被抵消。
> - **Batch=8（Compute-bound）**：Tensor Core 的 INT8 算力密度是 FP32 的 4 倍，在计算饱和区完全释放，2.91× 加速符合理论预期。
>
> **结论：量化精度的选择应以实际部署 batch size 为准，而非单纯追求最低精度。**

### 现象二：FP16 在低延迟场景的统治地位

> FP16 在 batch=1 延迟 **0.312 ms**，比 FP32 快 **2.42×**，甚至优于 INT8（0.747 ms）。原因在于 FP16 同时占据两个优势：
>
> - Memory bandwidth 减半（参数 2 bytes vs 4 bytes），访存压力直接减半；
> - Tensor Core 原生 FP16 计算，无需量化误差权衡；
> - 精度损失极小，足以覆盖绝大多数推理场景。
>
> **延迟敏感场景（在线推理、自动驾驶感知）优先选 FP16；吞吐敏感场景（离线批处理）优先选 INT8。**

### 现象三：Implicit INT8 PTQ 的局限性与 Explicit Q/DQ 演进方向

> YOLO11n INT8 未能超越 FP32（537 vs 553 img/s），根因在于：Ultralytics 导出的 ONNX 图中包含大量 `Dequantize` 节点，TRT 的 implicit quantization 遇到这些节点时报 `invalid precision Int8, ignored`，相关层被迫回退 FP32，连续量化层的 kernel fusion 链断裂，反而引入了格式转换开销。
>
> 这揭示了 PTQ implicit 工作流的本质局限——它依赖 TRT 自动判断哪些层可量化，面对复杂计算图时失控。**TRT 10.1+ 推荐的 Explicit Q/DQ 工作流**（在 ONNX 图中预先插入 `QuantizeLinear`/`DequantizeLinear` 节点）赋予开发者精细控制量化边界的能力，是工业级量化部署的演进方向，也是本项目下一步的扩展目标。

---

## 🛠️ 环境要求

| 依赖 | 版本要求 |
| :--- | :--- |
| CUDA Toolkit | ≥ 12.4 |
| TensorRT | 10.x（验证于 10.15.1） |
| CMake | ≥ 3.18 |
| GCC | ≥ 9（C++17） |
| Python | 3.10+（仅 ONNX 导出脚本） |

> **GPU 架构说明**：SM 7.0+（Volta 及以上）。SM 12.0（Blackwell / RTX 50 系）完整支持，CUDA 12.4 以 SM 90 forward-compatible 模式运行；编译 SM 120 原生 kernel 需升级至 CUDA ≥ 12.8。

---

## ⚡ Quick Start

### Step 1 — 导出 ONNX 模型

```bash
# 创建 Python 虚拟环境并安装依赖
python3 -m venv scripts/.venv
source scripts/.venv/bin/activate
pip install torch torchvision onnx ultralytics onnxslim

# ResNet18：dynamo=False 保证单文件输出，TRT 可直接解析
python scripts/export_resnet.py

# YOLO11n：dynamic=True 动态 batch，nms=False 由 C++ 实现后处理
python scripts/export_yolo.py
```

### Step 2 — CMake 编译

```bash
mkdir build && cd build

# 默认 SM 90（CUDA 12.4，RTX 5070 Ti forward-compatible）
cmake .. -DCMAKE_BUILD_TYPE=Release

# 可选：指定 SM 120（需 CUDA >= 12.8）
# cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120

cmake --build . -j$(nproc)
```

编译产出的可执行文件：

| 目标 | 说明 |
| :--- | :--- |
| `trt_builder` / `trt_builder_fp16` / `trt_builder_int8` | ResNet18 三精度 engine 编译 |
| `trt_infer` | ResNet18 推理基准测试 |
| `trt_yolo_builder` / `trt_yolo_builder_fp16` / `trt_yolo_builder_int8` | YOLO11n 三精度 engine 编译 |
| `trt_yolo_infer` | YOLO11n 推理 + NMS 基准测试 |

### Step 3 — 编译 Engine 并运行基准

```bash
cd ..  # 回到项目根目录

# ── ResNet18 ──────────────────────────────────────────────────────────────────
./build/trt_builder                               # FP32 engine → models/resnet18.engine
./build/trt_builder_fp16                          # FP16 engine
./build/trt_builder_int8                          # INT8 engine（首次运行 ~2 min 校准）

./build/trt_infer models/resnet18.engine       1  # Batch=1 基准
./build/trt_infer models/resnet18.engine       8  # Batch=8 基准
./build/trt_infer models/resnet18_fp16.engine  1
./build/trt_infer models/resnet18_int8.engine  8

# ── YOLO11n ───────────────────────────────────────────────────────────────────
./build/trt_yolo_builder                          # FP32 engine
./build/trt_yolo_builder_fp16                     # FP16 engine
./build/trt_yolo_builder_int8                     # INT8 engine

./build/trt_yolo_infer models/yolo11n_fp32.engine  1  # Batch=1 基准
./build/trt_yolo_infer models/yolo11n_fp16.engine  4  # Batch=4 最优吞吐
```

---

## 📐 设计决策说明

| 决策点 | 选择 | 理由 |
| :--- | :--- | :--- |
| ONNX 导出器 | `dynamo=False` | torch 2.x dynamo 导出器拆分 `.onnx.data` 外部文件，TRT parser 不支持单独加载 |
| NMS 实现位置 | C++ 侧（`nms=False`） | ONNX NMS 算子变长输出破坏 TRT 静态内存布局，C++ 实现更灵活可控 |
| ONNX opset | 12 | TRT 10 对 opset 12–17 支持最成熟，YOLO11 所有算子已覆盖 |
| 校准数据 | 合成数据（512 batch） | 无需真实数据集即可完成校准；值域与真实图片吻合，scale factor 可靠 |
| GPU 计时方案 | CUDA Events（GPU）/ chrono（CPU） | `enqueueV3` 异步，必须用 Events；D2H+NMS 是同步 CPU 操作，chrono 足够精确 |
| CUDA 架构默认值 | SM 90 | CUDA 12.4 不支持编译 SM 120；TRT 10.15.1 运行时支持 SM 120 forward-compatible |

---

## 🔭 未来扩展方向

- [ ] **CUDA NMS**：将 NMS 移至 GPU，消除 D2H 回传，解决 Batch=4 后处理瓶颈（当前 D2H+NMS 4 ms > GPU 推理 2.3 ms）
- [ ] **Explicit Q/DQ 工作流**：对 YOLO11n 实现 TRT 10.1+ 显式量化，突破 implicit PTQ 的量化覆盖率限制
- [ ] **FP8 支持**：RTX 50 系（SM 12.0）原生支持 FP8，待 CUDA 12.8 升级后验证
- [ ] **DLA offload**：面向 Orin 等车载平台，探索 Conv 层向 DLA 的卸载策略
- [ ] **真实图片校准集**：替换合成数据，进一步提升 INT8 精度上限

---

## 📄 License

MIT License. 详见 [LICENSE](LICENSE) 文件。
