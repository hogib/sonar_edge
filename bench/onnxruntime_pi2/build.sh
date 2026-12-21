#!/bin/bash
# Cross-compile ONNX Runtime 1.31.1 (CPU EP) for armhf (Raspberry Pi 2, Debian trixie, Python 3.13).
set -x
cd /w/ort
NP=/w/sysroot/x/usr/lib/arm-linux-gnueabihf/python3-numpy/numpy/_core/include
python3 tools/ci_build/build.py --build_dir /w/b --config Release --update --build --parallel 16 \
  --skip_tests --build_wheel --allow_running_as_root --cmake_generator Ninja \
  --compile_no_warning_as_error --skip_submodule_sync \
  --path_to_protoc_exe /w/protoc/bin/protoc \
  --cmake_extra_defines CMAKE_TOOLCHAIN_FILE=/w/armhf.cmake \
     Python_INCLUDE_DIR=/usr/include/python3.13 Python_NumPy_INCLUDE_DIR=$NP \
     onnxruntime_BUILD_UNIT_TESTS=OFF
echo BUILD_EXIT=$?
