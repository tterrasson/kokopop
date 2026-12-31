cmake_minimum_required(VERSION 3.24)

project(kokopop
  VERSION 0.1.0
  DESCRIPTION "Standalone Kokoro GGUF runtime"
  LANGUAGES C CXX)

option(KOKOPOP_BUILD_TESTS "Build kokopop unit tests" OFF)
option(KOKOPOP_BUILD_TOOLS "Build kokopop command line tools" ON)
option(KOKOPOP_ENABLE_WEBGPU "Enable WebGPU backend (Dawn on native, Emdawnwebgpu on web)" OFF)
option(KOKOPOP_BUILD_WEB "Build the browser JS/TS package (requires Emscripten)" ${EMSCRIPTEN})
if(KOKOPOP_BUILD_WEB AND NOT EMSCRIPTEN)
  message(FATAL_ERROR "KOKOPOP_BUILD_WEB requires emcmake cmake")
endif()
if(EMSCRIPTEN)
  include(cmake/wasm-options.cmake)
endif()

option(KOKOPOP_ENABLE_METAL "Enable Metal (GPU) backend" OFF)
option(KOKOPOP_ENABLE_CUDA "Enable CUDA (GPU) backend" OFF)
option(KOKOPOP_ENABLE_VULKAN "Enable Vulkan (GPU) backend" OFF)
option(KOKOPOP_VULKAN_VALIDATE "Enable Vulkan validation layers in ggml" OFF)
option(KOKOPOP_VULKAN_DEBUG "Enable Vulkan debug output in ggml" OFF)
option(KOKOPOP_VULKAN_MEMORY_DEBUG "Enable Vulkan memory debug output in ggml" OFF)
option(KOKOPOP_VULKAN_SHADER_DEBUG_INFO "Enable Vulkan shader debug info in ggml" OFF)
option(KOKOPOP_ENABLE_OPENCL "Enable OpenCL (GPU) backend" OFF)
option(KOKOPOP_OPENCL_PROFILING "Enable OpenCL profiling in ggml" OFF)
set(KOKOPOP_OPENCL_TARGET_VERSION "300" CACHE STRING
  "OpenCL target version passed to ggml (try 200 on older Adreno drivers)")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Use -O3 for Release builds while preserving the standard Release NDEBUG define.
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_C_FLAGS_RELEASE "-O3 -DNDEBUG")

include(FetchContent)

FetchContent_Declare(
  ggml
  GIT_REPOSITORY https://github.com/ggml-org/ggml.git
  GIT_TAG        v1.4.0
  GIT_SHALLOW    FALSE
  # Patches (bumped to v1.4.0):
  # Fix 4: dispatch CONV_TRANSPOSE_1D with 32 threads/group and simd_sum
  #         reduction, avoiding GPU watchdog on large generator dims.
  # Apply only when the patch still matches. This keeps re-configure
  # idempotent without leaving .rej files in FetchContent sources.
  # Note: Fix 3 (scalar NORM kernel) is merged upstream in GGML a056a26, and
  #       Fix 5 (CUDA IM2COL grid-dim Y overflow) in GGML 0ce7ad3; both patches
  #       have been dropped.
  # Fix 6: retain the OpenCL SIN/COS, conv1d, convtranspose1d, LSTM and snake
  #         kernels and the flat/dim-0 broadcast paths in ggml's modular
  #         OpenCL backend. Use upstream's Adreno xmem f16 GEMM and narrow-N
  #         variants instead of the old local GEMM patch.
  # Fix 7: run ggml's `-Wl,-v` linker probe inside the ggml build dir. With
  #         Emscripten the probe has no -o, so emcc otherwise links
  #         a.out.js/a.out.wasm into the directory emcmake was invoked from
  #         (the source tree root) at every configure.
  PATCH_COMMAND
    ${CMAKE_COMMAND} -DPATCH_FILE=${CMAKE_CURRENT_SOURCE_DIR}/patches/ggml-conv-transpose-1d-simd.patch -P ${CMAKE_CURRENT_SOURCE_DIR}/tools/apply_patch_if_needed.cmake
    COMMAND
    ${CMAKE_COMMAND} -DPATCH_FILE=${CMAKE_CURRENT_SOURCE_DIR}/patches/ggml-opencl-adreno.patch -P ${CMAKE_CURRENT_SOURCE_DIR}/tools/apply_patch_if_needed.cmake
    COMMAND
    ${CMAKE_COMMAND} -DPATCH_FILE=${CMAKE_CURRENT_SOURCE_DIR}/patches/ggml-emscripten-probe-workdir.patch -P ${CMAKE_CURRENT_SOURCE_DIR}/tools/apply_patch_if_needed.cmake
)
if(KOKOPOP_ENABLE_CUDA)
  set(GGML_CUDA ON CACHE BOOL "" FORCE)
endif()
if(KOKOPOP_ENABLE_VULKAN)
  find_path(KOKOPOP_SPIRV_HEADERS_INCLUDE_DIR
    NAMES
      spirv/unified1/spirv.hpp
      spirv-headers/spirv.hpp
      spirv.hpp
    PATHS
      ENV VULKAN_SDK
    PATH_SUFFIXES
      include
      Include
  )
  if(NOT KOKOPOP_SPIRV_HEADERS_INCLUDE_DIR)
    message(FATAL_ERROR
      "kokopop: Vulkan backend requires SPIR-V headers "
      "(spirv/unified1/spirv.hpp). Install spirv-headers, e.g. "
      "`brew install spirv-headers` on macOS.")
  endif()
  set(GGML_VULKAN ON CACHE BOOL "" FORCE)
  set(GGML_VULKAN_VALIDATE ${KOKOPOP_VULKAN_VALIDATE} CACHE BOOL "" FORCE)
  set(GGML_VULKAN_DEBUG ${KOKOPOP_VULKAN_DEBUG} CACHE BOOL "" FORCE)
  set(GGML_VULKAN_MEMORY_DEBUG ${KOKOPOP_VULKAN_MEMORY_DEBUG} CACHE BOOL "" FORCE)
  set(GGML_VULKAN_SHADER_DEBUG_INFO ${KOKOPOP_VULKAN_SHADER_DEBUG_INFO} CACHE BOOL "" FORCE)
endif()
if(KOKOPOP_ENABLE_OPENCL)
  # No SPIR-V-headers equivalent here: what ggml-opencl needs is
  # find_package(OpenCL) to succeed, which it does itself. Deliberately do NOT
  # call find_package(OpenCL) in kokopop's own CMake — cross-compiling embedders
  # (Android) pre-seed OpenCL_INCLUDE_DIR / OpenCL_LIBRARY as cache variables,
  # the same way ESPEAK_NG_LIBRARY is injected today.
  set(GGML_OPENCL ON CACHE BOOL "" FORCE)
  set(GGML_OPENCL_EMBED_KERNELS ON CACHE BOOL "" FORCE)
  set(GGML_OPENCL_USE_ADRENO_KERNELS ON CACHE BOOL "" FORCE)
  set(GGML_OPENCL_TARGET_VERSION ${KOKOPOP_OPENCL_TARGET_VERSION} CACHE STRING "" FORCE)
  set(GGML_OPENCL_PROFILING ${KOKOPOP_OPENCL_PROFILING} CACHE BOOL "" FORCE)
endif()
set(GGML_WEBGPU ${KOKOPOP_ENABLE_WEBGPU} CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(ggml)
if(KOKOPOP_ENABLE_VULKAN AND TARGET ggml-vulkan)
  target_include_directories(ggml-vulkan PRIVATE ${KOKOPOP_SPIRV_HEADERS_INCLUDE_DIR})
endif()

FetchContent_Declare(
  doctest
  GIT_REPOSITORY https://github.com/doctest/doctest.git
  GIT_TAG        v2.4.11
  GIT_SHALLOW    TRUE
)
# CMake 4.x removed support for cmake_minimum_required < 3.5.
# Set before MakeAvailable so the policy applies when doctest's CMakeLists is processed.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
FetchContent_MakeAvailable(doctest)
unset(CMAKE_POLICY_VERSION_MINIMUM)

FetchContent_Declare(
  yyjson
  GIT_REPOSITORY https://github.com/ibireme/yyjson.git
  GIT_TAG        0.13.0
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(yyjson)

find_package(Threads REQUIRED)

if(EMSCRIPTEN)
  include(cmake/wasm-espeak.cmake)
else()
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(ESPEAK_NG QUIET espeak-ng)
endif()

# pkg_check_modules produces two library lists, and only one of them links.
#
#   <PREFIX>_LIBRARIES       bare names ("espeak-ng"), the -l flags. Resolving
#                            them needs <PREFIX>_LIBRARY_DIRS on the link line,
#                            so on their own they only work when the library
#                            happens to sit in a default search path — which
#                            /opt/homebrew/lib and /usr/local/lib are not.
#   <PREFIX>_LINK_LIBRARIES  the same libraries as absolute paths (CMake >= 3.12,
#                            and this project already requires 3.24).
#
# Prefer the absolute paths; keep the bare names plus their directories as the
# fallback, for a pkg-config file that somehow declares no resolvable path.
function(kokopop_pkg_link_libraries prefix out_var)
  if(${prefix}_LINK_LIBRARIES)
    set(${out_var} "${${prefix}_LINK_LIBRARIES}" PARENT_SCOPE)
  else()
    set(${out_var} "${${prefix}_LIBRARIES}" PARENT_SCOPE)
    link_directories(${${prefix}_LIBRARY_DIRS})
  endif()
endfunction()

if(ESPEAK_NG_FOUND)
  kokopop_pkg_link_libraries(ESPEAK_NG KOKOPOP_ESPEAK_LIBRARIES)
  set(KOKOPOP_ESPEAK_INCLUDE_DIRS ${ESPEAK_NG_INCLUDE_DIRS})
else()
  find_path(ESPEAK_NG_INCLUDE_DIR espeak-ng/speak_lib.h)
  find_library(ESPEAK_NG_LIBRARY espeak-ng)
  if(ESPEAK_NG_INCLUDE_DIR AND ESPEAK_NG_LIBRARY)
    set(KOKOPOP_ESPEAK_LIBRARIES ${ESPEAK_NG_LIBRARY})
    set(KOKOPOP_ESPEAK_INCLUDE_DIRS ${ESPEAK_NG_INCLUDE_DIR})
  endif()
endif()

endif()

# Prefer a compatible system library, otherwise build the pinned API backport.
if(NOT EMSCRIPTEN)
  include(CMakePushCheckState)
  include(CheckCXXSymbolExists)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_INCLUDES ${KOKOPOP_ESPEAK_INCLUDE_DIRS})
  set(CMAKE_REQUIRED_LIBRARIES ${KOKOPOP_ESPEAK_LIBRARIES})
  # Recheck when users upgrade or change the selected system library.
  unset(KOKOPOP_SYSTEM_ESPEAK_TERMINATOR CACHE)
  if(KOKOPOP_ESPEAK_LIBRARIES)
    check_cxx_symbol_exists(espeak_TextToPhonemesWithTerminator
      "espeak-ng/speak_lib.h" KOKOPOP_SYSTEM_ESPEAK_TERMINATOR)
  endif()
  cmake_pop_check_state()
  if(NOT KOKOPOP_ESPEAK_LIBRARIES OR NOT KOKOPOP_SYSTEM_ESPEAK_TERMINATOR)
    message(STATUS "kokopop: using bundled eSpeak-ng with Piper clause API")
    include(cmake/bundled-espeak.cmake)
  endif()
endif()

option(KOKOPOP_ENABLE_OPUS "Enable Ogg/Opus streaming output" ON)

if(KOKOPOP_ENABLE_OPUS)
  if(NOT PkgConfig_FOUND)
    find_package(PkgConfig REQUIRED)
  endif()
  pkg_check_modules(OPUS QUIET opus)
  pkg_check_modules(OGG QUIET ogg)
  pkg_check_modules(OPUSENC QUIET libopusenc)
  if(NOT OPUS_FOUND OR NOT OGG_FOUND OR NOT OPUSENC_FOUND)
    set(KOKOPOP_ENABLE_OPUS OFF)
    if(NOT OPUS_FOUND)
      message(STATUS "kokopop: opus not found — Ogg/Opus output disabled (install libopus-dev / opus)")
    endif()
    if(NOT OGG_FOUND)
      message(STATUS "kokopop: ogg not found — Ogg/Opus output disabled (install libogg-dev / libogg)")
    endif()
    if(NOT OPUSENC_FOUND)
      message(STATUS "kokopop: libopusenc not found — Ogg/Opus output disabled (install libopusenc-dev / libopusenc)")
    endif()
  else()
    kokopop_pkg_link_libraries(OPUS KOKOPOP_OPUS_LIBRARIES)
    kokopop_pkg_link_libraries(OGG KOKOPOP_OGG_LIBRARIES)
    kokopop_pkg_link_libraries(OPUSENC KOKOPOP_OPUSENC_LIBRARIES)
    message(STATUS "kokopop: Ogg/Opus output enabled")
  endif()
else()
  message(STATUS "kokopop: Ogg/Opus output disabled")
endif()

# Core utilities
set(_kokopop_core_sources
  src/core/backend_names.cpp
  src/core/error.cpp
  src/core/file_mapping.cpp
  src/core/replace.cpp
  src/core/utf8.cpp
  src/core/wav.cpp
  src/core/ogg_opus_encoder.cpp
)

# Backend module
set(_kokopop_backend_sources
  src/backend/cpu.cpp
  src/backend/registry.cpp
)
if(KOKOPOP_ENABLE_METAL)
  list(APPEND _kokopop_backend_sources src/backend/metal.cpp)
  list(APPEND _kokopop_backend_sources src/backend/metal_lstm.mm)
  list(APPEND _kokopop_backend_sources src/backend/metal_stft.mm)
  list(APPEND _kokopop_backend_sources src/backend/metal_vocoder.mm)
  # These files own Metal objects through plain C++ members and never call
  # release: without ARC every buffer and pipeline outlives its state.
  set_source_files_properties(
    src/backend/metal_lstm.mm
    src/backend/metal_stft.mm
    src/backend/metal_vocoder.mm
    PROPERTIES COMPILE_OPTIONS -fobjc-arc)
endif()
if(KOKOPOP_ENABLE_CUDA)
  list(APPEND _kokopop_backend_sources src/backend/cuda.cpp)
endif()
if(KOKOPOP_ENABLE_VULKAN)
  list(APPEND _kokopop_backend_sources src/backend/vulkan.cpp)
endif()
if(KOKOPOP_ENABLE_OPENCL)
  list(APPEND _kokopop_backend_sources src/backend/opencl.cpp)
endif()

if(KOKOPOP_ENABLE_WEBGPU)
  list(APPEND _kokopop_backend_sources src/backend/webgpu.cpp)
endif()

# Model module (GGUF loading + architecture dispatch)
set(_kokopop_model_sources
  src/model/model.cpp
  src/model/arch.cpp
)

# Architecture implementations
set(_kokopop_arch_sources
  src/arch/sanotts/sano_noise.cpp
  src/arch/sanotts/sano_tokenizer.cpp
  src/arch/sanotts/sano_frontend_text.cpp
  src/arch/sanotts/sano_graph.cpp
  src/arch/sanotts/sano_arch.cpp
  src/arch/sanotts/sano_frontend.cpp
  src/arch/sanotts/sano_piperlite.cpp
  src/arch/sanotts/sano_vocos.cpp
  src/arch/kokoro/kokoro_arch.cpp
  src/arch/kokoro/kokoro.cpp
  src/arch/kokoro/diffusion_sampler.cpp
  src/arch/kokoro/graph_ops.cpp
  src/arch/kokoro/audio_utils.cpp
  src/arch/kokoro/lstm_fused.cpp
)

# Synthesis module (phonemization + chunking + main synth)
set(_kokopop_synthesis_sources
  src/synthesis/phonemizer.cpp
  src/synthesis/synth.cpp
  src/synthesis/synthesis_session.cpp
  src/synthesis/chunker/chunker.cpp
  src/synthesis/chunker/text_normalizer.cpp
  src/synthesis/chunker/text_splitter.cpp
  src/synthesis/g2p/zh_g2p.cpp
)

# Audio post-processing
set(_kokopop_audio_sources
  src/audio/audio_postprocess.cpp
  src/audio/audio_encoder.cpp
  src/audio/istft.cpp
)

# Streaming module
set(_kokopop_streaming_sources
  src/streaming/streaming.cpp
)

# STDIO streaming module
set(_kokopop_stdio_sources
  src/stdio/stdio_stream.cpp
)

# Playback module
set(_kokopop_playback_sources
  src/playback/playback_stdout.cpp
  src/playback/playback_factory.cpp
)

# Core Audio on macOS
if(APPLE)
  list(APPEND _kokopop_playback_sources src/playback/playback_coreaudio.cpp)
  set(KOKOPOP_HAS_COREAUDIO 1)
endif()

# Warnings apply to kokopop's own targets only. Dependencies fetched via
# FetchContent (ggml, doctest, yyjson) and the bundled eSpeak build keep
# their own compile flags.
add_library(kokopop_warnings INTERFACE)
if(MSVC)
  target_compile_options(kokopop_warnings INTERFACE /W4)
else()
  target_compile_options(kokopop_warnings INTERFACE -Wall -Wextra -Wpedantic)
endif()

add_library(kokopop
  ${_kokopop_core_sources}
  ${_kokopop_backend_sources}
  ${_kokopop_model_sources}
  ${_kokopop_arch_sources}
  ${_kokopop_synthesis_sources}
  ${_kokopop_audio_sources}
  ${_kokopop_streaming_sources}
  ${_kokopop_stdio_sources}
  ${_kokopop_playback_sources}
  src/kokopop.cpp
)

if(KOKOPOP_BUNDLED_ESPEAK)
  include(GNUInstallDirs)
  add_dependencies(kokopop ${KOKOPOP_ESPEAK_DATA_TARGET})
  target_compile_definitions(kokopop PRIVATE
    KOKOPOP_ESPEAK_BUILD_DATA_DIR="${KOKOPOP_ESPEAK_DATA_DIR}"
    KOKOPOP_ESPEAK_INSTALL_DATA_DIR="${CMAKE_INSTALL_FULL_DATADIR}/kokopop/espeak-ng-data")
endif()

target_include_directories(kokopop
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    $<BUILD_INTERFACE:${yyjson_SOURCE_DIR}/src>
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model
    ${CMAKE_CURRENT_SOURCE_DIR}/src/arch
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis/chunker
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis/g2p
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio
    ${CMAKE_CURRENT_SOURCE_DIR}/src/backend
    ${CMAKE_CURRENT_SOURCE_DIR}/src/streaming
    ${CMAKE_CURRENT_SOURCE_DIR}/src/stdio
    ${CMAKE_CURRENT_SOURCE_DIR}/src/playback
    ${KOKOPOP_ESPEAK_INCLUDE_DIRS}
)

target_link_libraries(kokopop
  PRIVATE
    ggml
    Threads::Threads
    ${KOKOPOP_ESPEAK_LIBRARIES}
    yyjson
    kokopop_warnings
)

if(KOKOPOP_ENABLE_OPUS)
  target_compile_definitions(kokopop PUBLIC KOKOPOP_HAS_OPUS)
  target_include_directories(kokopop PRIVATE
    ${OPUSENC_INCLUDE_DIRS}
    ${OPUS_INCLUDE_DIRS}
    ${OGG_INCLUDE_DIRS}
  )
  target_link_libraries(kokopop PRIVATE
    ${KOKOPOP_OPUSENC_LIBRARIES}
    ${KOKOPOP_OPUS_LIBRARIES}
    ${KOKOPOP_OGG_LIBRARIES}
  )
endif()

if(APPLE AND KOKOPOP_HAS_COREAUDIO)
  target_link_libraries(kokopop PRIVATE
    "-framework AudioToolbox"
    "-framework CoreAudio"
  )
  message(STATUS "kokopop: Core Audio playback enabled (macOS)")
endif()

if(KOKOPOP_ENABLE_METAL)
  target_compile_definitions(kokopop PUBLIC KOKOPOP_HAS_METAL)
  target_link_libraries(kokopop PRIVATE
    "-framework Metal"
    "-framework Foundation"
  )
  message(STATUS "kokopop: Metal backend enabled")
else()
  message(STATUS "kokopop: Metal backend disabled (CPU-only)")
endif()

if(KOKOPOP_ENABLE_CUDA)
  target_compile_definitions(kokopop PUBLIC KOKOPOP_HAS_CUDA)
  message(STATUS "kokopop: CUDA backend enabled")
else()
  message(STATUS "kokopop: CUDA backend disabled")
endif()

if(KOKOPOP_ENABLE_VULKAN)
  target_compile_definitions(kokopop PUBLIC KOKOPOP_HAS_VULKAN)
  message(STATUS "kokopop: Vulkan backend enabled")
else()
  message(STATUS "kokopop: Vulkan backend disabled")
endif()

if(KOKOPOP_ENABLE_OPENCL)
  target_compile_definitions(kokopop PUBLIC KOKOPOP_HAS_OPENCL)
  message(STATUS "kokopop: OpenCL backend enabled")
else()
  message(STATUS "kokopop: OpenCL backend disabled")
endif()

if(KOKOPOP_ENABLE_WEBGPU)
  target_compile_definitions(kokopop PUBLIC KOKOPOP_HAS_WEBGPU)
endif()
if(KOKOPOP_BUILD_WEB)
  add_subdirectory(web)
endif()

if(KOKOPOP_BUILD_TOOLS)
  add_executable(kokopop_say tools/kokopop_say.cpp)
  target_include_directories(kokopop_say PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/playback
  )
  target_link_libraries(kokopop_say PRIVATE kokopop kokopop_warnings)

  add_executable(kokopop_probe tools/kokopop_probe.cpp)
  target_include_directories(kokopop_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model
    ${CMAKE_CURRENT_SOURCE_DIR}/src/arch
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis/chunker
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis/g2p
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio
    ${CMAKE_CURRENT_SOURCE_DIR}/src/backend
    ${CMAKE_CURRENT_SOURCE_DIR}/src/streaming
    ${CMAKE_CURRENT_SOURCE_DIR}/src/playback
    $<BUILD_INTERFACE:${ggml_SOURCE_DIR}/include>
  )
  target_link_libraries(kokopop_probe PRIVATE kokopop kokopop_warnings)

  # Streaming tool (stdio + HTTP server)
  add_executable(kokopop_stream
    tools/kokopop_stream.cpp
    src/http/async_http_parser.cpp
    src/http/http_server.cpp
    src/http/http_response_writer.cpp
    src/http/http_audio_stream_encoder.cpp
    src/http/async_server.cpp
    src/http/synthesis_scheduler.cpp
  )
  target_include_directories(kokopop_stream PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model
    ${CMAKE_CURRENT_SOURCE_DIR}/src/arch
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis/chunker
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio
    ${CMAKE_CURRENT_SOURCE_DIR}/src/backend
    ${CMAKE_CURRENT_SOURCE_DIR}/src/streaming
    ${CMAKE_CURRENT_SOURCE_DIR}/src/stdio
    ${CMAKE_CURRENT_SOURCE_DIR}/src/playback
    ${CMAKE_CURRENT_SOURCE_DIR}/src/http
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    $<BUILD_INTERFACE:${ggml_SOURCE_DIR}/include>
  )
  target_link_libraries(kokopop_stream PRIVATE kokopop yyjson kokopop_warnings)

  # Audio playback tool
  add_executable(kokopop_play tools/kokopop_play.cpp)
  target_include_directories(kokopop_play PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/playback
  )
  target_link_libraries(kokopop_play PRIVATE kokopop kokopop_warnings)

  # Adaptive mode benchmark (TTFB + inter-chunk timing)
  add_executable(kokopop_bench_adaptative
    tools/kokopop_bench_adaptative.cpp
    src/http/synthesis_scheduler.cpp
  )
  target_include_directories(kokopop_bench_adaptative PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model
    ${CMAKE_CURRENT_SOURCE_DIR}/src/arch
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis/chunker
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio
    ${CMAKE_CURRENT_SOURCE_DIR}/src/backend
    ${CMAKE_CURRENT_SOURCE_DIR}/src/streaming
    ${CMAKE_CURRENT_SOURCE_DIR}/src/http
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    $<BUILD_INTERFACE:${ggml_SOURCE_DIR}/include>
  )
  target_link_libraries(kokopop_bench_adaptative PRIVATE kokopop yyjson kokopop_warnings)

  # RT benchmark tool (synthesis speed measurement)
  add_executable(kokopop_rt tools/kokopop_rt.cpp)
  target_include_directories(kokopop_rt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model
    ${CMAKE_CURRENT_SOURCE_DIR}/src/streaming
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis/chunker
    $<BUILD_INTERFACE:${ggml_SOURCE_DIR}/include>
  )
  target_link_libraries(kokopop_rt PRIVATE kokopop kokopop_warnings)
endif()

if(KOKOPOP_BUILD_TESTS)
  enable_testing()
  add_executable(kokopop_tests
    tests/test_main.cpp
    src/http/async_http_parser.cpp
    src/http/async_server.cpp
    src/http/http_audio_stream_encoder.cpp
    src/http/http_response_writer.cpp
    src/http/http_server.cpp
    src/http/synthesis_scheduler.cpp
  )
  target_include_directories(kokopop_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model
    ${CMAKE_CURRENT_SOURCE_DIR}/src/arch
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis/chunker
    ${CMAKE_CURRENT_SOURCE_DIR}/src/audio
    ${CMAKE_CURRENT_SOURCE_DIR}/src/backend
    ${CMAKE_CURRENT_SOURCE_DIR}/src/streaming
    ${CMAKE_CURRENT_SOURCE_DIR}/src/playback
    $<BUILD_INTERFACE:${yyjson_SOURCE_DIR}/src>
  )
  # Committed test data (the sanoTTS G2P parity corpus) is found by absolute
  # path: the tests must pass from any build directory, not only one that
  # happens to sit inside the source tree.
  target_compile_definitions(kokopop_tests PRIVATE
    KOKOPOP_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  target_link_libraries(kokopop_tests PRIVATE kokopop doctest::doctest ggml yyjson kokopop_warnings)
  if(KOKOPOP_ENABLE_METAL)
    # The Metal kernel tests read the device's allocated size.
    target_link_libraries(kokopop_tests PRIVATE "-framework Metal" objc)
  endif()
  include(${doctest_SOURCE_DIR}/scripts/cmake/doctest.cmake)
  doctest_discover_tests(kokopop_tests)

  # Exercise the real playback implementation with a deterministic AudioQueue
  # device, without requiring macOS or emitting sound during the test suite.
  add_executable(kokopop_playback_tests
    tests/test_playback_coreaudio.cpp
    src/playback/playback_coreaudio.cpp)
  target_include_directories(kokopop_playback_tests PRIVATE tests/mocks src)
  target_link_libraries(kokopop_playback_tests PRIVATE doctest::doctest Threads::Threads kokopop_warnings)
  add_test(NAME kokopop_playback_tests COMMAND kokopop_playback_tests)
  set_tests_properties(kokopop_playback_tests PROPERTIES TIMEOUT 15)
endif()

option(KOKOPOP_BUILD_BENCH "Build kokopop benchmarks (kokopop_bench requires a GGUF)" OFF)
if(KOKOPOP_BUILD_BENCH)
  # iSTFT micro-benchmark: no model, no backend — just the two kernels at the
  # sizes the two architectures use.
  add_executable(kokopop_bench_istft tests/bench_istft.cpp)
  target_include_directories(kokopop_bench_istft PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_link_libraries(kokopop_bench_istft PRIVATE kokopop kokopop_warnings)

  add_executable(kokopop_bench tests/bench_main.cpp)
  target_include_directories(kokopop_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model
    ${CMAKE_CURRENT_SOURCE_DIR}/src/arch
    ${CMAKE_CURRENT_SOURCE_DIR}/src/synthesis
    $<BUILD_INTERFACE:${ggml_SOURCE_DIR}/include>
  )
  target_link_libraries(kokopop_bench PRIVATE kokopop ggml kokopop_warnings)
endif()

# ---------------------------------------------------------------------------
# Install and export
#
# Off when kokopop is a subdirectory of another project (the Python bindings
# build it that way): a consumer's `cmake --install` should not deposit this
# library and its headers alongside its own.
# ---------------------------------------------------------------------------
option(KOKOPOP_INSTALL "Generate the kokopop install rules"
       ${PROJECT_IS_TOP_LEVEL})
if(KOKOPOP_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)

  install(TARGETS kokopop
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
  install(FILES include/kokopop.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  if(KOKOPOP_BUNDLED_ESPEAK)
    # Private names avoid overwriting an older system eSpeak installation.
    install(FILES $<TARGET_FILE:espeak-ng>
      DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RENAME ${CMAKE_STATIC_LIBRARY_PREFIX}kokopop-espeak${CMAKE_STATIC_LIBRARY_SUFFIX})
    install(FILES $<TARGET_FILE:ucd>
      DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RENAME ${CMAKE_STATIC_LIBRARY_PREFIX}kokopop-espeak-ucd${CMAKE_STATIC_LIBRARY_SUFFIX})
    install(DIRECTORY ${KOKOPOP_ESPEAK_DATA_DIR}
      DESTINATION ${CMAKE_INSTALL_DATADIR}/kokopop)
  endif()

  if(KOKOPOP_BUILD_TOOLS)
    install(TARGETS kokopop_say kokopop_stream kokopop_play kokopop_probe
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()

  # The package file declares the imported target by hand rather than going
  # through `install(EXPORT)`.
  #
  # kokopop links ggml privately, and CMake records a private dependency in
  # the export interface whatever the library type. `install(EXPORT)` then
  # refuses the target, because ggml is in no export set: upstream installs it
  # with a plain `install(TARGETS ggml LIBRARY PUBLIC_HEADER)` and hand-writes
  # its own config file. Nothing downstream can add an upstream target to our
  # export set after the fact, so the config below is written directly. It
  # pulls ggml and yyjson back in only for a static build, where the consumer
  # does need them on its link line.
  if(BUILD_SHARED_LIBS)
    set(KOKOPOP_LIBRARY_FILE
        ${CMAKE_SHARED_LIBRARY_PREFIX}kokopop${CMAKE_SHARED_LIBRARY_SUFFIX})
    set(KOKOPOP_LIBRARY_TYPE SHARED)
  else()
    set(KOKOPOP_LIBRARY_FILE
        ${CMAKE_STATIC_LIBRARY_PREFIX}kokopop${CMAKE_STATIC_LIBRARY_SUFFIX})
    set(KOKOPOP_LIBRARY_TYPE STATIC)
  endif()

  # What a static kokopop leaves to the consumer's link line: exactly the
  # private dependencies above, named as the installed packages export them.
  # `CMAKE_CXX_IMPLICIT_LINK_LIBRARIES` is what makes a *C* consumer of the
  # static archive link: the API is C, the implementation is C++, and nothing
  # in a C project pulls in the C++ runtime on its own.
  set(KOKOPOP_STATIC_LINK_LIBRARIES
      ggml::ggml yyjson::yyjson Threads::Threads
      ${KOKOPOP_ESPEAK_LIBRARIES}
      ${CMAKE_CXX_IMPLICIT_LINK_LIBRARIES})
  if(KOKOPOP_BUNDLED_ESPEAK)
    list(REMOVE_ITEM KOKOPOP_STATIC_LINK_LIBRARIES espeak-ng)
    list(APPEND KOKOPOP_STATIC_LINK_LIBRARIES kokopop::espeak)
  endif()
  if(KOKOPOP_ENABLE_OPUS)
    list(APPEND KOKOPOP_STATIC_LINK_LIBRARIES
      ${KOKOPOP_OPUSENC_LIBRARIES}
      ${KOKOPOP_OPUS_LIBRARIES}
      ${KOKOPOP_OGG_LIBRARIES})
  endif()
  if(APPLE AND KOKOPOP_HAS_COREAUDIO)
    list(APPEND KOKOPOP_STATIC_LINK_LIBRARIES
      "-framework AudioToolbox" "-framework CoreAudio")
  endif()
  if(KOKOPOP_ENABLE_METAL)
    list(APPEND KOKOPOP_STATIC_LINK_LIBRARIES
      "-framework Metal" "-framework Foundation")
  endif()

  set(KOKOPOP_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/kokopop)

  configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/kokopop-config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/kokopop-config.cmake
    INSTALL_DESTINATION ${KOKOPOP_CMAKE_DIR}
    PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR)

  write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/kokopop-config-version.cmake
    COMPATIBILITY SameMinorVersion)

  install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/kokopop-config.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/kokopop-config-version.cmake
    DESTINATION ${KOKOPOP_CMAKE_DIR})
endif()
