cmake_minimum_required(VERSION 3.24)
project(QuantLeak VERSION 0.3.0 LANGUAGES C CXX)

option(QUANTLEAK_ENABLE_CUDA "Build llama.cpp with its CUDA backend" OFF)
option(BUILD_SHARED_LIBS "Build llama.cpp as shared libraries" OFF)

include(cmake/llama.cmake)

# >>> M4A manager: execution options and GPU telemetry (no llama.cpp dependency)
find_package(Threads REQUIRED)
add_library(quantleak_execution STATIC src/execution.cpp)
# >>> M4A Worker A: execution backend sources (edit only inside this block)
# <<< M4A Worker A
# >>> M4A Worker C: GPU telemetry sources (edit only inside this block)
target_sources(quantleak_execution PRIVATE src/gpu_telemetry.cpp)
# <<< M4A Worker C
target_compile_features(quantleak_execution PUBLIC cxx_std_20)
target_include_directories(quantleak_execution PUBLIC include)
target_link_libraries(quantleak_execution PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
if(QUANTLEAK_ENABLE_CUDA)
    target_compile_definitions(quantleak_execution PRIVATE QUANTLEAK_CUDA_BUILD=1)
endif()
set_target_properties(quantleak_execution PROPERTIES CXX_EXTENSIONS OFF)
# >>> M4B.1a Worker A: sources (edit only inside this block)
# write_file_atomically (report.hpp) with its file-operation seam. Lives here because
# quantleak_benchmark is defined later and links this library.
target_sources(quantleak_execution PRIVATE src/atomic_write.cpp)
# <<< M4B.1a Worker A
# >>> M4B.1a Worker B: sources (edit only inside this block)
add_library(quantleak_environment STATIC src/environment_compare.cpp src/environment_capture.cpp)
target_compile_features(quantleak_environment PUBLIC cxx_std_20)
target_include_directories(quantleak_environment PUBLIC include)
target_link_libraries(quantleak_environment PUBLIC vendor::nlohmann quantleak_execution PRIVATE llama vendor::hash)
set_target_properties(quantleak_environment PROPERTIES CXX_EXTENSIONS OFF)
# Deferred because quantleak_benchmark is defined below.
cmake_language(DEFER CALL target_link_libraries quantleak_benchmark PUBLIC quantleak_environment)
if(QUANTLEAK_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(quantleak_environment PRIVATE CUDA::cudart)
    if(QUANTLEAK_CUDA_ARCHITECTURES)
        string(REPLACE ";" "," QUANTLEAK_ENV_CUDA_ARCHITECTURES "${QUANTLEAK_CUDA_ARCHITECTURES}")
    else()
        set(QUANTLEAK_ENV_CUDA_ARCHITECTURES "default")
    endif()
    target_compile_definitions(quantleak_environment PRIVATE QUANTLEAK_CUDA_BUILD=1
        QUANTLEAK_CUDA_TOOLKIT_VERSION="${CUDAToolkit_VERSION}"
        QUANTLEAK_CUDA_ARCHITECTURES="${QUANTLEAK_ENV_CUDA_ARCHITECTURES}")
endif()
# <<< M4B.1a Worker B
# <<< M4A manager

add_library(quantleak_inference STATIC src/inference.cpp)
# >>> M3 Worker A: conversation engine (edit only inside this block)
target_sources(quantleak_inference PRIVATE src/conversation.cpp src/llama_support.cpp)
# <<< M3 Worker A
target_compile_features(quantleak_inference PUBLIC cxx_std_20)
target_include_directories(quantleak_inference PUBLIC include)
target_link_libraries(quantleak_inference PUBLIC quantleak_execution PRIVATE llama)
set_target_properties(quantleak_inference PROPERTIES CXX_EXTENSIONS OFF)

set(QUANTLEAK_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
add_custom_target(quantleak_git_revision
    COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DOUTPUT=${QUANTLEAK_GENERATED_DIR}/quantleak_git_revision.hpp"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_revision.cmake"
    BYPRODUCTS "${QUANTLEAK_GENERATED_DIR}/quantleak_git_revision.hpp"
    VERBATIM)

# Statistics, telemetry, and reporting. Independent of llama.cpp inference.
add_library(quantleak_benchmark STATIC
    src/benchmark.cpp src/build_info.cpp src/report.cpp src/telemetry.cpp src/execution_json.cpp)
add_dependencies(quantleak_benchmark quantleak_git_revision)
target_compile_features(quantleak_benchmark PUBLIC cxx_std_20)
target_include_directories(quantleak_benchmark PUBLIC include
    PRIVATE src "${QUANTLEAK_GENERATED_DIR}")
target_compile_definitions(quantleak_benchmark PRIVATE
    QUANTLEAK_VERSION="${PROJECT_VERSION}"
    QUANTLEAK_LLAMA_REVISION="${QUANTLEAK_LLAMA_REVISION}"
    QUANTLEAK_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    QUANTLEAK_BUILD_TYPE="$<CONFIG>")
target_link_libraries(quantleak_benchmark PUBLIC quantleak_execution vendor::nlohmann
    PRIVATE vendor::hash)
set_target_properties(quantleak_benchmark PROPERTIES CXX_EXTENSIONS OFF)

# >>> M3 Worker B: reliability tests, fixtures and detectors (edit only inside this block)
# Pure logic: must not link llama.cpp or quantleak_inference.
add_library(quantleak_reliability STATIC
    src/reliability_fixtures.cpp src/reliability_detectors.cpp src/reliability_trials.cpp)
target_compile_features(quantleak_reliability PUBLIC cxx_std_20)
target_include_directories(quantleak_reliability PUBLIC include)
set_target_properties(quantleak_reliability PROPERTIES CXX_EXTENSIONS OFF)
# <<< M3 Worker B

# >>> M3 Worker C: reliability runner and artifacts (edit only inside this block)
# Planning, execution loop, aggregation and JSON. Must not link quantleak_inference.
add_library(quantleak_reliability_runner STATIC
    src/reliability_runner.cpp src/reliability_report.cpp src/reliability_checkpoint.cpp)
target_compile_features(quantleak_reliability_runner PUBLIC cxx_std_20)
target_include_directories(quantleak_reliability_runner PUBLIC include PRIVATE src)
target_link_libraries(quantleak_reliability_runner PUBLIC quantleak_reliability quantleak_benchmark
    quantleak_execution
    PRIVATE vendor::nlohmann vendor::hash)
set_target_properties(quantleak_reliability_runner PROPERTIES CXX_EXTENSIONS OFF)
set(QUANTLEAK_RELIABILITY_EXECUTABLE_SOURCES src/reliability_cli.cpp src/reliability_isolation.cpp)
# <<< M3 Worker C

add_executable(quantleak
    src/main.cpp src/cli.cpp src/benchmark_cli.cpp src/isolated_trial.cpp
    ${QUANTLEAK_RELIABILITY_EXECUTABLE_SOURCES})
target_link_libraries(quantleak PRIVATE
    quantleak_benchmark quantleak_inference quantleak_reliability_runner vendor::nlohmann)
set_target_properties(quantleak PROPERTIES CXX_EXTENSIONS OFF)

include(CTest)
set(QUANTLEAK_TEST_MODEL "" CACHE FILEPATH "Verified Qwen3-0.6B GGUF for model-backed CTest cases")
if(BUILD_TESTING)
    function(quantleak_add_test_executable name)
        cmake_parse_arguments(PARSE_ARGV 1 arg "" "" "SOURCES;LIBRARIES")
        add_executable(${name} ${arg_SOURCES})
        target_compile_features(${name} PRIVATE cxx_std_20)
        target_include_directories(${name} PRIVATE include src)
        target_link_libraries(${name} PRIVATE ${arg_LIBRARIES})
        set_target_properties(${name} PROPERTIES CXX_EXTENSIONS OFF)
    endfunction()

    quantleak_add_test_executable(quantleak_cli_tests
        SOURCES tests/cli/cli_tests.cpp tests/cli/benchmark_stub.cpp tests/cli/reliability_stub.cpp
            src/cli.cpp
        LIBRARIES quantleak_execution)
    add_test(NAME cli_fake_inference COMMAND quantleak_cli_tests)

    quantleak_add_test_executable(quantleak_inference_tests
        SOURCES tests/inference/inference_tests.cpp LIBRARIES quantleak_inference)
    add_test(NAME inference_model_free COMMAND quantleak_inference_tests)

    quantleak_add_test_executable(quantleak_timing_tests
        SOURCES tests/inference/timing_tests.cpp)
    add_test(NAME inference_timing COMMAND quantleak_timing_tests)

    quantleak_add_test_executable(quantleak_measured_generation_tests
        SOURCES tests/inference/measured_generation_tests.cpp LIBRARIES quantleak_inference)
    add_test(NAME measured_generation_model_free COMMAND quantleak_measured_generation_tests)

    quantleak_add_test_executable(quantleak_benchmark_tests
        SOURCES tests/benchmark/benchmark_tests.cpp LIBRARIES quantleak_benchmark)
    add_test(NAME benchmark_statistics COMMAND quantleak_benchmark_tests)

    # Links a fake generate_measured, so it must not link quantleak_inference.
    quantleak_add_test_executable(quantleak_isolated_trial_tests
        SOURCES tests/benchmark/isolated_trial_tests.cpp src/isolated_trial.cpp
        LIBRARIES quantleak_benchmark vendor::nlohmann)
    add_test(NAME benchmark_isolated_trial COMMAND quantleak_isolated_trial_tests)

    # Links a fake run_isolated_trial and fake services.
    quantleak_add_test_executable(quantleak_benchmark_cli_tests
        SOURCES tests/benchmark/benchmark_cli_tests.cpp src/benchmark_cli.cpp
        LIBRARIES quantleak_benchmark vendor::nlohmann)
    add_test(NAME benchmark_cli COMMAND quantleak_benchmark_cli_tests)

    quantleak_add_test_executable(quantleak_telemetry_tests
        SOURCES tests/telemetry/telemetry_tests.cpp LIBRARIES quantleak_benchmark)
    add_test(NAME telemetry COMMAND quantleak_telemetry_tests)

    quantleak_add_test_executable(quantleak_report_tests
        SOURCES tests/report/report_tests.cpp LIBRARIES quantleak_benchmark vendor::nlohmann)
    add_test(NAME report COMMAND quantleak_report_tests)

    # >>> M4A manager tests
    quantleak_add_test_executable(quantleak_execution_interface_tests
        SOURCES tests/execution/execution_interface_tests.cpp LIBRARIES quantleak_benchmark)
    if(QUANTLEAK_ENABLE_CUDA)
        target_compile_definitions(quantleak_execution_interface_tests PRIVATE QUANTLEAK_EXPECT_CUDA=1)
    endif()
    add_test(NAME execution_interface COMMAND quantleak_execution_interface_tests)
    # <<< M4A manager tests

    # >>> M4A Worker A tests (edit only inside this block)
    # Uses the private llama.cpp helpers directly.
    quantleak_add_test_executable(quantleak_execution_backend_tests
        SOURCES tests/execution/execution_backend_tests.cpp LIBRARIES quantleak_inference llama)
    if(QUANTLEAK_ENABLE_CUDA)
        target_compile_definitions(quantleak_execution_backend_tests PRIVATE QUANTLEAK_EXPECT_CUDA=1)
    endif()
    add_test(NAME execution_backend COMMAND quantleak_execution_backend_tests)
    if(QUANTLEAK_TEST_MODEL)
        add_test(NAME execution_cpu_real_model
            COMMAND quantleak_execution_backend_tests cpu "${QUANTLEAK_TEST_MODEL}")
        set_tests_properties(execution_cpu_real_model PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
        if(QUANTLEAK_ENABLE_CUDA) # needs a CUDA GPU
            add_test(NAME execution_cuda_real_model
                COMMAND quantleak_execution_backend_tests cuda "${QUANTLEAK_TEST_MODEL}")
            set_tests_properties(execution_cuda_real_model PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
        endif()
    endif()
    # <<< M4A Worker A tests

    # >>> M4A Worker B tests (edit only inside this block)
    if(QUANTLEAK_TEST_MODEL)
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        add_test(NAME reliability_resume_real_model COMMAND "${CMAKE_COMMAND}"
            "-DQUANTLEAK=$<TARGET_FILE:quantleak>" "-DMODEL=${QUANTLEAK_TEST_MODEL}"
            "-DPYTHON=${Python3_EXECUTABLE}" "-DVALIDATOR=${PROJECT_SOURCE_DIR}/scripts/results/validate_reliability.py"
            "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/reliability_resume"
            -P "${PROJECT_SOURCE_DIR}/tests/reliability/resume_real_model.cmake")
        set_tests_properties(reliability_resume_real_model PROPERTIES TIMEOUT 900 RUN_SERIAL TRUE)
    endif()
    # <<< M4A Worker B tests

    # >>> M4A Worker C tests (edit only inside this block)
    quantleak_add_test_executable(quantleak_gpu_telemetry_tests
        SOURCES tests/telemetry/gpu_telemetry_tests.cpp
        LIBRARIES quantleak_benchmark vendor::nlohmann)
    add_test(NAME gpu_telemetry COMMAND quantleak_gpu_telemetry_tests)
    # <<< M4A Worker C tests

    # >>> M4B.1a Worker A tests (edit only inside this block)
    # Fake NVML library through the loader seam: GPU-present behaviour without a GPU.
    quantleak_add_test_executable(quantleak_nvml_provider_tests
        SOURCES tests/telemetry/nvml_provider_tests.cpp LIBRARIES quantleak_execution)
    add_test(NAME nvml_provider COMMAND quantleak_nvml_provider_tests)

    # Injected file-operation failures, so they also apply to root.
    quantleak_add_test_executable(quantleak_atomic_write_tests
        SOURCES tests/report/atomic_write_tests.cpp LIBRARIES quantleak_execution)
    add_test(NAME atomic_write COMMAND quantleak_atomic_write_tests)
    # <<< M4B.1a Worker A tests

    # >>> M4B.1a Worker B tests (edit only inside this block)
    quantleak_add_test_executable(quantleak_environment_compatibility_tests
        SOURCES tests/environment/compatibility_tests.cpp LIBRARIES quantleak_environment)
    quantleak_add_test_executable(quantleak_environment_capture_tests
        SOURCES tests/environment/capture_tests.cpp LIBRARIES quantleak_environment)
    add_test(NAME environment_capture COMMAND quantleak_environment_capture_tests)
    add_test(NAME environment_compatibility COMMAND quantleak_environment_compatibility_tests
        "${PROJECT_SOURCE_DIR}/tests/fixtures/environment/compatibility-cases.json")
    if(QUANTLEAK_TEST_MODEL)
        add_test(NAME environment_matrix_reader_real_model COMMAND "${Python3_EXECUTABLE}" -B
            "${PROJECT_SOURCE_DIR}/tests/reliability/matrix_reader_e2e.py"
            "$<TARGET_FILE:quantleak>" "${QUANTLEAK_TEST_MODEL}" "${PROJECT_SOURCE_DIR}")
        set_tests_properties(environment_matrix_reader_real_model PROPERTIES TIMEOUT 900 RUN_SERIAL TRUE)
    endif()
    # <<< M4B.1a Worker B tests

    # >>> M3 Worker A tests (edit only inside this block)
    quantleak_add_test_executable(quantleak_conversation_tests
        SOURCES tests/conversation/conversation_tests.cpp LIBRARIES quantleak_inference)
    add_test(NAME conversation_model_free COMMAND quantleak_conversation_tests)
    if(QUANTLEAK_TEST_MODEL)
        add_test(NAME conversation_real_model
            COMMAND quantleak_conversation_tests "${QUANTLEAK_TEST_MODEL}")
        set_tests_properties(conversation_real_model PROPERTIES
            TIMEOUT 600 RUN_SERIAL TRUE)
    endif()
    # <<< M3 Worker A tests

    # >>> M3 Worker B tests (edit only inside this block)
    foreach(name fixture detector trial contract)
        quantleak_add_test_executable(quantleak_reliability_${name}_tests
            SOURCES tests/reliability/${name}_tests.cpp LIBRARIES quantleak_reliability)
        add_test(NAME reliability_${name} COMMAND quantleak_reliability_${name}_tests)
    endforeach()
    # <<< M3 Worker B tests

    # >>> M3 Worker C tests (edit only inside this block)
    # Links fake conversation engine openers in runner_tests.cpp; must not link quantleak_inference.
    quantleak_add_test_executable(quantleak_reliability_runner_tests
        SOURCES tests/reliability/runner_tests.cpp src/reliability_isolation.cpp
        LIBRARIES quantleak_reliability_runner vendor::nlohmann)
    add_test(NAME reliability_runner COMMAND quantleak_reliability_runner_tests)

    quantleak_add_test_executable(quantleak_reliability_report_tests
        SOURCES tests/reliability/report_tests.cpp
        LIBRARIES quantleak_reliability_runner vendor::nlohmann)
    add_test(NAME reliability_report COMMAND quantleak_reliability_report_tests)

    # Links a fake run_isolated_reliability_trial and fake services.
    quantleak_add_test_executable(quantleak_reliability_cli_tests
        SOURCES tests/reliability/reliability_cli_tests.cpp src/reliability_cli.cpp
        LIBRARIES quantleak_reliability_runner vendor::nlohmann)
    add_test(NAME reliability_cli COMMAND quantleak_reliability_cli_tests)
    # <<< M3 Worker C tests

    if(QUANTLEAK_TEST_MODEL)
        add_test(NAME inference_real_model
            COMMAND quantleak_inference_tests "${QUANTLEAK_TEST_MODEL}")
        add_test(NAME measured_generation_real_model
            COMMAND quantleak_measured_generation_tests "${QUANTLEAK_TEST_MODEL}")
        set_tests_properties(inference_real_model measured_generation_real_model
            PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
    endif()

    find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME model_tooling
            COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover -s scripts/models -p "test_*.py"
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
        add_test(NAME result_tooling
            COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover -s scripts/results -p "test_*.py"
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
        # >>> M4A Worker B Python tests (edit only inside this block)
        add_test(NAME experiment_tooling COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover -s scripts/experiments -p "test_*.py" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
        # <<< M4A Worker B Python tests
        # >>> M4A Worker C Python tests (edit only inside this block)
        add_test(NAME gpu_diagnose_tooling
            COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover -s scripts/gpu -p "test_*.py"
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
        add_test(NAME colab_tooling
            COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover -s scripts/colab -p "test_*.py"
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
        # <<< M4A Worker C Python tests
        # >>> M4B.1a Worker A Python tests (edit only inside this block)
        # <<< M4B.1a Worker A Python tests
        # >>> M4B.1a Worker B Python tests (edit only inside this block)
        # <<< M4B.1a Worker B Python tests
        if(QUANTLEAK_TEST_MODEL)
            add_test(NAME benchmark_real_model
                COMMAND "${CMAKE_COMMAND}"
                    "-DQUANTLEAK=$<TARGET_FILE:quantleak>"
                    "-DMODEL=${QUANTLEAK_TEST_MODEL}"
                    "-DPYTHON=${Python3_EXECUTABLE}"
                    "-DVALIDATOR=${PROJECT_SOURCE_DIR}/scripts/results/validate_result.py"
                    "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/benchmark_real_model.json"
                    -P "${PROJECT_SOURCE_DIR}/tests/benchmark/real_model.cmake")
            set_tests_properties(benchmark_real_model PROPERTIES TIMEOUT 300 RUN_SERIAL TRUE)
            # >>> M3 Worker C real-model test (edit only inside this block)
            add_test(NAME reliability_real_model
                COMMAND "${CMAKE_COMMAND}"
                    "-DQUANTLEAK=$<TARGET_FILE:quantleak>"
                    "-DMODEL=${QUANTLEAK_TEST_MODEL}"
                    "-DPYTHON=${Python3_EXECUTABLE}"
                    "-DVALIDATOR=${PROJECT_SOURCE_DIR}/scripts/results/validate_reliability.py"
                    "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/reliability_real_model.json"
                    -P "${PROJECT_SOURCE_DIR}/tests/reliability/real_model.cmake")
            set_tests_properties(reliability_real_model PROPERTIES TIMEOUT 900 RUN_SERIAL TRUE)
            # <<< M3 Worker C real-model test
        endif()
    endif()
endif()
