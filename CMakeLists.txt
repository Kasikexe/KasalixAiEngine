cmake_minimum_required(VERSION 3.20)

project(kasalix_inference_engine VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(KASALIX_BUILD_TESTS "Build the unit/integration tests" ON)
option(KASALIX_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(KASALIX_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(KASALIX_NATIVE_CPU
  "Enable host-specific x86 tuning (-march=native). Do not use for published baselines." OFF)

# Path to a real supported GGUF file. When set, CTest gains a real-model smoke test.
set(KASALIX_MODEL_PATH "" CACHE FILEPATH "Optional real model path for the smoke CTest")

find_package(Threads REQUIRED)

set(KASALIX_CORE_SOURCES
  src/common/error.cpp
  src/common/json.cpp
  src/common/json_reader.cpp
  src/api/session.cpp
  src/api/server.cpp
  src/logging/log.cpp
  src/memory/process_memory.cpp
  src/tensor/dtype.cpp
  src/tensor/tensor.cpp
  src/ops/ops.cpp
  src/backend/cpu/thread_pool.cpp
  src/model/gguf.cpp
  src/model/config.cpp
  src/model/model.cpp
  src/model/forward.cpp
  src/model/prompt.cpp
  src/tokenizer/utf8.cpp
  src/tokenizer/tokenizer.cpp
  src/sampling/greedy.cpp
  src/sampling/sampler.cpp
  src/generation/generator.cpp
  src/metrics/metrics.cpp
  src/config/cli.cpp
  src/engine/engine.cpp
)

add_library(kasalix_core STATIC ${KASALIX_CORE_SOURCES})
target_include_directories(kasalix_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  # Vendored single-header HTTP server (MIT, see NOTICE.md and the license
  # notice at the top of third_party/cpp-httplib/httplib.h).
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib")
target_link_libraries(kasalix_core PUBLIC Threads::Threads)
if(WIN32)
  # psapi: peak working-set query. ws2_32: winsock, required by the vendored HTTP
  # server (cpp-httplib) since 2.0.0.
  target_link_libraries(kasalix_core PUBLIC psapi ws2_32)
endif()

if(MSVC)
  target_compile_options(kasalix_core PRIVATE /W4 /permissive- /utf-8)
  if(KASALIX_WARNINGS_AS_ERRORS)
    target_compile_options(kasalix_core PRIVATE /WX)
  endif()
else()
  target_compile_options(kasalix_core PRIVATE
    -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wcast-align -Wunused)
  if(KASALIX_WARNINGS_AS_ERRORS)
    target_compile_options(kasalix_core PRIVATE -Werror)
  endif()
endif()

if(KASALIX_NATIVE_CPU)
  if(MSVC)
    target_compile_options(kasalix_core PRIVATE /arch:AVX2)
  else()
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=native" KASALIX_HAS_MARCH_NATIVE)
    if(KASALIX_HAS_MARCH_NATIVE)
      target_compile_options(kasalix_core PRIVATE -march=native)
    else()
      message(WARNING "KASALIX_NATIVE_CPU requested but -march=native is unavailable")
    endif()
  endif()
endif()

if(KASALIX_SANITIZE AND NOT MSVC)
  # Sanitizer runtimes are not installed with every MinGW toolchain. Detect the
  # capability instead of producing a link failure that looks like a project bug.
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS "-fsanitize=address,undefined")
  check_cxx_source_compiles("int main() { return 0; }" KASALIX_SANITIZERS_AVAILABLE)
  unset(CMAKE_REQUIRED_FLAGS)
  if(KASALIX_SANITIZERS_AVAILABLE)
    target_compile_options(kasalix_core PRIVATE -fsanitize=address,undefined
      -fno-omit-frame-pointer -g)
    target_link_options(kasalix_core PUBLIC -fsanitize=address,undefined)
    message(STATUS "AddressSanitizer/UndefinedBehaviorSanitizer enabled")
  else()
    message(WARNING
      "KASALIX_SANITIZE was requested but this toolchain has no ASan/UBSan runtime; "
      "building without sanitizers")
  endif()
endif()

add_executable(kasalix-engine src/main.cpp)
target_link_libraries(kasalix-engine PRIVATE kasalix_core)
target_include_directories(kasalix-engine PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

if(KASALIX_BUILD_TESTS)
  enable_testing()

  file(GLOB_RECURSE KASALIX_TEST_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp")
  add_executable(kasalix-tests ${KASALIX_TEST_SOURCES})
  target_link_libraries(kasalix-tests PRIVATE kasalix_core)
  target_include_directories(kasalix-tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/tests"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/model")
  target_compile_definitions(kasalix-tests PRIVATE
    KASALIX_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")

  add_test(NAME unit COMMAND kasalix-tests)
  set_tests_properties(unit PROPERTIES TIMEOUT 600)

  set(KASALIX_TINY_MODEL
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tiny-llama/tiny-llama.gguf")

  add_test(NAME cli_tiny_run
    COMMAND kasalix-engine run --model "${KASALIX_TINY_MODEL}"
            --prompt "hello engine" --max-new-tokens 4 --json --quiet)
  set_tests_properties(cli_tiny_run PROPERTIES
    PASS_REGULAR_EXPRESSION "\"finish_reason\"" TIMEOUT 120)

  add_test(NAME cli_inspect
    COMMAND kasalix-engine inspect --model "${KASALIX_TINY_MODEL}" --json)
  set_tests_properties(cli_inspect PROPERTIES
    PASS_REGULAR_EXPRESSION "\"architecture\" : \"llama\"" TIMEOUT 60)

  add_test(NAME cli_unsupported_arch
    COMMAND ${CMAKE_COMMAND}
            -DMODE=bad_model
            -DCLI=$<TARGET_FILE:kasalix-engine>
            -DMODEL=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tiny-llama/unsupported-arch.gguf
            -DEXPECTED=unsupported_architecture
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/expect_failure.cmake)
  set_tests_properties(cli_unsupported_arch PROPERTIES TIMEOUT 60)

  add_test(NAME cli_bad_prompt_flags
    COMMAND ${CMAKE_COMMAND}
            -DMODE=bad_option
            -DCLI=$<TARGET_FILE:kasalix-engine>
            -DMODEL=${KASALIX_TINY_MODEL}
            -DEXPECTED=invalid_request
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/expect_failure.cmake)
  set_tests_properties(cli_bad_prompt_flags PROPERTIES TIMEOUT 60)

  # End-to-end HTTP API test: a Python script drives the documented endpoints over
  # loopback against a real server process (docs/api.md is the contract).
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME api_integration
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/api/api_integration.py
              $<TARGET_FILE:kasalix-engine> ${KASALIX_TINY_MODEL})
    set_tests_properties(api_integration PROPERTIES TIMEOUT 300)
  else()
    message(STATUS "Python3 not found: the HTTP API integration test is disabled")
  endif()

  if(KASALIX_MODEL_PATH AND Python3_Interpreter_FOUND)
    # Acceptance: the HTTP API carries real inference, not just fixture math — a chat
    # completion against actual weights, replayed through the SSE stream byte-identically,
    # driven both directly and through examples/api_client.py.
    add_test(NAME api_real_model
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/api/api_real_model.py
              $<TARGET_FILE:kasalix-engine> ${KASALIX_MODEL_PATH})
    set_tests_properties(api_real_model PROPERTIES TIMEOUT 600)
  endif()

  if(KASALIX_MODEL_PATH)
    add_test(NAME real_model_smoke
      COMMAND kasalix-engine run --model "${KASALIX_MODEL_PATH}"
              --prompt "What is the capital of France?" --chat
              --max-new-tokens 16 --json --quiet)
    set_tests_properties(real_model_smoke PROPERTIES
      PASS_REGULAR_EXPRESSION "\"generated_tokens\" : 16" TIMEOUT 600)
  endif()
endif()
