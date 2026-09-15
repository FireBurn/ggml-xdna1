cmake_minimum_required(VERSION 3.16)
project(ggml-xdna1 VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(XDNA1_NATIVE "Build for the host CPU (-march=native)" ON)
if(XDNA1_NATIVE)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" XDNA1_HAS_NATIVE)
    if(XDNA1_HAS_NATIVE)
        add_compile_options(-march=native)
    endif()
endif()

find_package(Threads REQUIRED)

# --- core: DRM driver + host tiling, no ggml dependency -----------------------
add_library(xdna1-core STATIC src/xdna1-driver.cpp src/xdna1-tiling.cpp src/xdna1-kernel.cpp
    src/xdna1-conv.cpp src/xdna1-fsr4.cpp)
target_include_directories(xdna1-core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(xdna1-core PUBLIC Threads::Threads)
# Linked into the plugin, so it needs the same visibility or its symbols leak
# out of the shared object regardless of the preset on ggml-xdna1.
set_target_properties(xdna1-core PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

add_executable(test-gemm tests/test-gemm.cpp)
target_link_libraries(test-gemm PRIVATE xdna1-core)

# Zero-copy probe against the iGPU; needs libdrm_amdgpu.
find_package(PkgConfig)
if(PkgConfig_FOUND)
    pkg_check_modules(DRM_AMDGPU IMPORTED_TARGET libdrm_amdgpu libdrm)
endif()
if(DRM_AMDGPU_FOUND)
    add_executable(test-dmabuf tests/test-dmabuf.cpp)
    target_link_libraries(test-dmabuf PRIVATE xdna1-core PkgConfig::DRM_AMDGPU)
endif()

# Upscaler prototype: runs kernel/gen_upscaler.py's design, checked bit-exactly.
add_executable(test-upscaler tests/test-upscaler.cpp)
target_link_libraries(test-upscaler PRIVATE xdna1-core)
add_executable(test-upscaler-frame tests/test-upscaler-frame.cpp)
target_link_libraries(test-upscaler-frame PRIVATE xdna1-core)
add_executable(fsr4-npu tools/fsr4/fsr4-npu.cpp)
target_link_libraries(fsr4-npu PRIVATE xdna1-core)
add_executable(test-aie-opcost tests/test-aie-opcost.cpp)
target_link_libraries(test-aie-opcost PRIVATE xdna1-core)

# GPU in the loop: Vulkan on the iGPU produces and consumes the NPU's operands.
find_package(Vulkan)
find_program(GLSLC glslc)
if(Vulkan_FOUND AND GLSLC)
    set(XDNA1_SHADER_OUT ${CMAKE_BINARY_DIR}/shaders)
    file(MAKE_DIRECTORY ${XDNA1_SHADER_OUT})
    set(XDNA1_SHADERS "")
    foreach(sh gen_a copy_c up_pack up_unpack up_shuffle)
        add_custom_command(
            OUTPUT ${XDNA1_SHADER_OUT}/${sh}.spv.inc
            COMMAND ${GLSLC} -fshader-stage=compute --target-env=vulkan1.1 -mfmt=num
                    -o ${XDNA1_SHADER_OUT}/${sh}.spv.inc ${CMAKE_CURRENT_SOURCE_DIR}/tests/shaders/${sh}.comp
            DEPENDS tests/shaders/${sh}.comp)
        list(APPEND XDNA1_SHADERS ${XDNA1_SHADER_OUT}/${sh}.spv.inc)
    endforeach()
    add_executable(test-vk-npu tests/test-vk-npu.cpp ${XDNA1_SHADERS})
    target_include_directories(test-vk-npu PRIVATE ${XDNA1_SHADER_OUT})
    target_link_libraries(test-vk-npu PRIVATE xdna1-core Vulkan::Vulkan)
    # Ground truth for porting FSR4 v07 INT8 to the NPU; see tools/fsr4/.
    add_executable(fsr4-gpu-reference tools/fsr4/fsr4-gpu-reference.cpp)
    target_link_libraries(fsr4-gpu-reference PRIVATE xdna1-core Vulkan::Vulkan)
    target_compile_definitions(fsr4-gpu-reference PRIVATE FSR4_WITH_XDNA1)
    add_executable(test-vk-upscaler tests/test-vk-upscaler.cpp ${XDNA1_SHADERS})
    target_include_directories(test-vk-upscaler PRIVATE ${XDNA1_SHADER_OUT})
    target_link_libraries(test-vk-upscaler PRIVATE xdna1-core Vulkan::Vulkan)
endif()

# --- ggml backend plugin, built only when ggml headers are located ------------
# Point GGML_SOURCE_DIR at a llama.cpp/ggml checkout, e.g.
#   cmake -B build -DGGML_SOURCE_DIR=/path/to/llama.cpp/ggml
set(GGML_SOURCE_DIR "" CACHE PATH "Path to a ggml source tree (…/llama.cpp/ggml)")

find_path(GGML_INCLUDE_DIR ggml-backend.h
    HINTS ${GGML_SOURCE_DIR}/include $ENV{GGML_SOURCE_DIR}/include
    PATH_SUFFIXES ggml)
find_path(GGML_IMPL_INCLUDE_DIR ggml-backend-impl.h
    HINTS ${GGML_SOURCE_DIR}/src $ENV{GGML_SOURCE_DIR}/src
    PATH_SUFFIXES ggml)

if(GGML_INCLUDE_DIR AND GGML_IMPL_INCLUDE_DIR)
    message(STATUS "ggml headers: ${GGML_INCLUDE_DIR} (+ impl ${GGML_IMPL_INCLUDE_DIR})")
    add_library(ggml-xdna1 SHARED src/ggml-xdna1.cpp)
    # Only the three ggml_backend_xdna1_* entry points are part of the plugin's
    # contract; without this the driver and tiling internals are all exported.
    set_target_properties(ggml-xdna1 PROPERTIES
        CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
    target_include_directories(ggml-xdna1 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${GGML_INCLUDE_DIR} ${GGML_IMPL_INCLUDE_DIR})
    target_link_libraries(ggml-xdna1 PRIVATE xdna1-core)
    # GGML_BACKEND_API only carries visibility("default") when GGML_BACKEND_SHARED is
    # defined, so without this the hidden preset above would hide the plugin's
    # own entry points too.
    target_compile_definitions(ggml-xdna1 PRIVATE GGML_BACKEND_SHARED GGML_BACKEND_BUILD)
    set_target_properties(ggml-xdna1 PROPERTIES PREFIX "lib" SUFFIX ".so")
    install(TARGETS ggml-xdna1 LIBRARY DESTINATION lib)
else()
    message(STATUS "ggml headers not found -- backend plugin skipped. "
                   "Configure with -DGGML_SOURCE_DIR=/path/to/llama.cpp/ggml to build it.")
endif()

install(TARGETS xdna1-core test-gemm
    RUNTIME DESTINATION bin ARCHIVE DESTINATION lib)
install(FILES include/ggml-xdna1.h DESTINATION include)
