# Runs the benchmark command on a real model and validates the file it writes.
file(REMOVE "${OUTPUT}")
execute_process(
    COMMAND "${QUANTLEAK}" benchmark --model "${MODEL}"
        --prompt "Name three primary colors in one short sentence. /no_think"
        --repetitions 2 --warmup 1 --max-tokens 8 --threads 2 --output "${OUTPUT}"
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${PYTHON}" -B "${VALIDATOR}" "${OUTPUT}" COMMAND_ERROR_IS_FATAL ANY)

file(READ "${OUTPUT}" result)
function(expect expected)
    string(JSON actual GET "${result}" ${ARGN})
    if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "${ARGN}: expected '${expected}', got '${actual}'")
    endif()
endfunction()
expect(2 aggregate completed_trials)
expect(8 trials 0 metrics generated_tokens)
expect(token_limit trials 0 output stop_reason)
expect(2 configuration threads)
expect(Q8_0 model quantization)
expect(unsupported measurement_availability gpu_memory status)

string(JSON first GET "${result}" trials 0 output text)
foreach(trial "trials;1" "warmup_trials;0")
    expect("${first}" ${trial} output text)
endforeach()
