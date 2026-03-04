cmake_minimum_required(VERSION 3.18)

# ── CUDA architecture MUST be set before project() ───────────────────────────
# project(LANGUAGES CUDA) auto-detects architecture; guards placed after it
# are already too late.
#
# TensorRT 10.15.1 ships libnvinfer_builder_resource_sm120.so, so SM 120 is
# supported at runtime. However nvcc 12.4 cannot *compile* for compute_120
# (requires nvcc >= 12.8).  Use sm_90 as the interim compile target; CUDA
# forward-compatibility allows the binary to run on RTX 5070 Ti (SM 12.0).
# Once CUDA 12.8+ is installed, flip the default below to 120.
# Command-line override: cmake -DCMAKE_CUDA_ARCHITECTURES=120 -B build
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 90)
endif()

project(trt_quant_engine
    VERSION 0.1.0
    LANGUAGES CXX CUDA
)

# ── C++ / CUDA standards ────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ── CUDA Toolkit ────────────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)

# ── TensorRT ─────────────────────────────────────────────────────────────────
# TensorRT does not ship a CMake package; locate headers and libs manually.
find_path(TRT_INCLUDE_DIR
    NAMES NvInfer.h
    PATHS /usr/include/x86_64-linux-gnu /usr/include
    REQUIRED
)
find_library(TRT_NVINFER_LIB
    NAMES nvinfer
    PATHS /usr/lib/x86_64-linux-gnu
    REQUIRED
)
find_library(TRT_NVONNXPARSER_LIB
    NAMES nvonnxparser
    PATHS /usr/lib/x86_64-linux-gnu
    REQUIRED
)

# ── Sources ─────────────────────────────────────────────────────────────────
set(SOURCES
    src/main.cpp
    src/dummy_kernel.cu
)

add_executable(trt_quant_engine ${SOURCES})

# ── Include paths ────────────────────────────────────────────────────────────
target_include_directories(trt_quant_engine
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
        ${TRT_INCLUDE_DIR}
)

# ── Link libraries ───────────────────────────────────────────────────────────
target_link_libraries(trt_quant_engine
    PRIVATE
        CUDA::cudart
        ${TRT_NVINFER_LIB}
        ${TRT_NVONNXPARSER_LIB}
)

# ── NVCC flags (separable compilation for future device-side linking) ────────
set_target_properties(trt_quant_engine PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# ── Compiler warnings ────────────────────────────────────────────────────────
target_compile_options(trt_quant_engine PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>
)

# ── trt_builder: pure-C++ TRT engine compiler (no CUDA kernel) ───────────────
add_executable(trt_builder src/build_engine.cpp)

target_include_directories(trt_builder
    PRIVATE
        ${CUDAToolkit_INCLUDE_DIRS}
        ${TRT_INCLUDE_DIR}
)

target_link_libraries(trt_builder
    PRIVATE
        CUDA::cudart
        ${TRT_NVINFER_LIB}
        ${TRT_NVONNXPARSER_LIB}
)

target_compile_options(trt_builder PRIVATE -Wall -Wextra -Wpedantic)

# ── trt_infer: Stage 4 inference benchmark ───────────────────────────────────
add_executable(trt_infer src/infer_engine.cpp)

target_include_directories(trt_infer
    PRIVATE
        ${CUDAToolkit_INCLUDE_DIRS}
        ${TRT_INCLUDE_DIR}
)

target_link_libraries(trt_infer
    PRIVATE
        CUDA::cudart
        ${TRT_NVINFER_LIB}
)

target_compile_options(trt_infer PRIVATE -Wall -Wextra -Wpedantic)

# ── trt_builder_fp16: FP16 engine builder ────────────────────────────────────
add_executable(trt_builder_fp16 src/build_engine_fp16.cpp)

target_include_directories(trt_builder_fp16
    PRIVATE
        ${CUDAToolkit_INCLUDE_DIRS}
        ${TRT_INCLUDE_DIR}
)

target_link_libraries(trt_builder_fp16
    PRIVATE
        CUDA::cudart
        ${TRT_NVINFER_LIB}
        ${TRT_NVONNXPARSER_LIB}
)

target_compile_options(trt_builder_fp16 PRIVATE
    -Wall -Wextra -Wpedantic -Wno-deprecated-declarations
)

# ── trt_builder_int8: Stage 5 INT8 PTQ engine builder ────────────────────────
add_executable(trt_builder_int8
    src/build_engine_int8.cpp
    src/calibrator.cpp
)

target_include_directories(trt_builder_int8
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
        ${TRT_INCLUDE_DIR}
)

target_link_libraries(trt_builder_int8
    PRIVATE
        CUDA::cudart
        ${TRT_NVINFER_LIB}
        ${TRT_NVONNXPARSER_LIB}
)

# INT8 calibration API (IInt8EntropyCalibrator2, BuilderFlag::kINT8, etc.) is
# deprecated in TRT 10.1 but still functional in 10.15.1.  Suppress the noise
# at target scope only; other targets retain full -Wdeprecated-declarations.
target_compile_options(trt_builder_int8 PRIVATE
    -Wall -Wextra -Wpedantic -Wno-deprecated-declarations
)

# ── trt_yolo_builder_fp16: YOLO11n FP16 engine builder ──────────────────────
add_executable(trt_yolo_builder_fp16 src/build_yolo_engine_fp16.cpp)

target_include_directories(trt_yolo_builder_fp16
    PRIVATE ${PROJECT_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS} ${TRT_INCLUDE_DIR}
)
target_link_libraries(trt_yolo_builder_fp16
    PRIVATE CUDA::cudart ${TRT_NVINFER_LIB} ${TRT_NVONNXPARSER_LIB}
)
target_compile_options(trt_yolo_builder_fp16 PRIVATE
    -Wall -Wextra -Wpedantic -Wno-deprecated-declarations
)

# ── trt_yolo_builder_int8: YOLO11n INT8 engine builder ──────────────────────
add_executable(trt_yolo_builder_int8
    src/build_yolo_engine_int8.cpp
    src/yolo_calibrator.cpp
)
target_include_directories(trt_yolo_builder_int8
    PRIVATE ${PROJECT_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS} ${TRT_INCLUDE_DIR}
)
target_link_libraries(trt_yolo_builder_int8
    PRIVATE CUDA::cudart ${TRT_NVINFER_LIB} ${TRT_NVONNXPARSER_LIB}
)
target_compile_options(trt_yolo_builder_int8 PRIVATE
    -Wall -Wextra -Wpedantic -Wno-deprecated-declarations
)

# ── trt_yolo_builder: YOLO11n FP32 engine builder ───────────────────────────
add_executable(trt_yolo_builder src/build_yolo_engine.cpp)

target_include_directories(trt_yolo_builder
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
        ${TRT_INCLUDE_DIR}
)

target_link_libraries(trt_yolo_builder
    PRIVATE
        CUDA::cudart
        ${TRT_NVINFER_LIB}
        ${TRT_NVONNXPARSER_LIB}
)

target_compile_options(trt_yolo_builder PRIVATE -Wall -Wextra -Wpedantic)

# ── trt_yolo_infer: YOLO11n inference + NMS benchmark ───────────────────────
add_executable(trt_yolo_infer
    src/infer_yolo.cpp
    src/yolo_postprocess.cpp
)

target_include_directories(trt_yolo_infer
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
        ${TRT_INCLUDE_DIR}
)

target_link_libraries(trt_yolo_infer
    PRIVATE
        CUDA::cudart
        ${TRT_NVINFER_LIB}
)

target_compile_options(trt_yolo_infer PRIVATE -Wall -Wextra -Wpedantic)

message(STATUS "CUDA Toolkit version : ${CUDAToolkit_VERSION}")
message(STATUS "CUDA architectures   : ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Build type           : ${CMAKE_BUILD_TYPE}")
message(STATUS "TensorRT include     : ${TRT_INCLUDE_DIR}")
message(STATUS "libnvinfer           : ${TRT_NVINFER_LIB}")
message(STATUS "libnvonnxparser      : ${TRT_NVONNXPARSER_LIB}")
