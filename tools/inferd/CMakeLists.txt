cmake_minimum_required(VERSION 3.20)
project(obuntu-inferd LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate llama.cpp headers (override with -DLLAMA_CPP_DIR=...)
set(LLAMA_CPP_DIR "" CACHE PATH "Path to llama.cpp source tree containing include/ and tools/mtmd/")
set(LLAMA_LIB_DIR "" CACHE PATH "Path to directory containing libllama.so, libmtmd.so, libggml.so")

find_path(LLAMA_INCLUDE_DIR
  NAMES llama.h
  HINTS
    "${LLAMA_CPP_DIR}/include"
    "$ENV{LLAMA_CPP_DIR}/include"
    "/usr/include"
    "/usr/local/include"
)

find_path(GGML_INCLUDE_DIR
  NAMES ggml.h
  HINTS
    "${LLAMA_CPP_DIR}/ggml/include"
    "$ENV{LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_INCLUDE_DIR}"
    "/usr/include"
    "/usr/local/include"
)

find_path(MTMD_INCLUDE_DIR
  NAMES mtmd.h
  HINTS
    "${LLAMA_CPP_DIR}/tools/mtmd"
    "$ENV{LLAMA_CPP_DIR}/tools/mtmd"
    "${LLAMA_INCLUDE_DIR}"
    "/usr/include"
    "/usr/local/include"
)

# libmtmd's helper header and nlohmann/json come from the same source tree. The tree must be the commit the
# libraries were built from (`llama-server --version` prints it): these C structs change between commits.
find_path(JSON_INCLUDE_DIR
  NAMES nlohmann/json.hpp
  HINTS "${LLAMA_CPP_DIR}/vendor" "$ENV{LLAMA_CPP_DIR}/vendor" "/usr/include" "/usr/local/include"
)

find_library(LLAMA_LIBRARY
  NAMES llama
  HINTS "${LLAMA_LIB_DIR}" "$ENV{LLAMA_LIB_DIR}" "$ENV{HOME}/.local/share/obuntu/llm-engines/llama-cuda" "/usr/local/lib/ollama" "/usr/local/lib" "/usr/lib"
)
find_library(MTMD_LIBRARY
  NAMES mtmd
  HINTS "${LLAMA_LIB_DIR}" "$ENV{LLAMA_LIB_DIR}" "$ENV{HOME}/.local/share/obuntu/llm-engines/llama-cuda" "/usr/local/lib/ollama" "/usr/local/lib" "/usr/lib"
)
find_library(GGML_LIBRARY
  NAMES ggml ggml-base
  HINTS "${LLAMA_LIB_DIR}" "$ENV{LLAMA_LIB_DIR}" "$ENV{HOME}/.local/share/obuntu/llm-engines/llama-cuda" "/usr/local/lib/ollama" "/usr/local/lib" "/usr/lib"
)

if (NOT JSON_INCLUDE_DIR OR NOT LLAMA_INCLUDE_DIR OR NOT MTMD_INCLUDE_DIR OR NOT LLAMA_LIBRARY OR NOT MTMD_LIBRARY)
  message(FATAL_ERROR "Missing libllama/libmtmd headers or libraries. Set -DLLAMA_CPP_DIR=... and -DLLAMA_LIB_DIR=...")
endif()

add_executable(obuntu-inferd obuntu_inferd.cpp)
target_include_directories(obuntu-inferd PRIVATE "${LLAMA_INCLUDE_DIR}" "${GGML_INCLUDE_DIR}" "${MTMD_INCLUDE_DIR}" "${JSON_INCLUDE_DIR}")
file(STRINGS "${MTMD_INCLUDE_DIR}/mtmd-helper.h" HAS_BATCH_CHUNK REGEX "mtmd_helper_decode_batch_chunk")
if (HAS_BATCH_CHUNK)
  target_compile_definitions(obuntu-inferd PRIVATE INFERD_HAS_BATCH_CHUNK)
endif()
target_link_libraries(obuntu-inferd PRIVATE "${LLAMA_LIBRARY}" "${MTMD_LIBRARY}" "${GGML_LIBRARY}" pthread)
target_compile_options(obuntu-inferd PRIVATE -O3 -Wall -Wextra -Wno-deprecated-declarations)

# OpenAI-compatible endpoint for the OS (--port), with the HTTP library llama.cpp itself ships.
find_file(HTTPLIB_SOURCE NAMES cpp-httplib/httplib.cpp HINTS "${LLAMA_CPP_DIR}/vendor" "$ENV{LLAMA_CPP_DIR}/vendor" NO_DEFAULT_PATH)
if (HTTPLIB_SOURCE)
  target_sources(obuntu-inferd PRIVATE "${HTTPLIB_SOURCE}")
  set_source_files_properties("${HTTPLIB_SOURCE}" PROPERTIES COMPILE_OPTIONS "-w")
  target_compile_definitions(obuntu-inferd PRIVATE INFERD_HTTP)
else()
  message(WARNING "cpp-httplib not found under LLAMA_CPP_DIR/vendor: building without --port")
endif()

option(OBUNTU_NATIVE_ARCH "Enable -march=native SIMD tuning for local CPU" ON)
if (OBUNTU_NATIVE_ARCH)
  target_compile_options(obuntu-inferd PRIVATE -march=native)
endif()

get_filename_component(LLAMA_RUNTIME_DIR "${LLAMA_LIBRARY}" DIRECTORY)
target_compile_definitions(obuntu-inferd PRIVATE OBUNTU_DEFAULT_BACKEND_DIR="${LLAMA_RUNTIME_DIR}")
set_target_properties(obuntu-inferd PROPERTIES
  BUILD_RPATH "${LLAMA_RUNTIME_DIR}"
  INSTALL_RPATH "${LLAMA_RUNTIME_DIR};/usr/local/lib/ollama"
)
