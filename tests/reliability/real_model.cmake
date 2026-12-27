# Runs the reliability command on a real model and validates the result document.
file(REMOVE "${OUTPUT}")

execute_process(
    COMMAND "${QUANTLEAK}" reliability
        --model "${MODEL}"
        --suite all
        --mode all
        --trials 1
        --max-tokens 64
        --threads 2
        --drift-turns 1
        --output "${OUTPUT}"
    RESULT_VARIABLE run_rc
    OUTPUT_VARIABLE run_stdout
    ERROR_VARIABLE run_stderr)

if(NOT EXISTS "${OUTPUT}")
    message(FATAL_ERROR
        "quantleak reliability exited ${run_rc} without writing ${OUTPUT}\n"
        "stdout:\n${run_stdout}\nstderr:\n${run_stderr}")
endif()

execute_process(
    COMMAND "${PYTHON}" -B "${VALIDATOR}" "${OUTPUT}"
    COMMAND_ERROR_IS_FATAL ANY)

file(READ "${OUTPUT}" result)

string(JSON run_state GET "${result}" run_state)
if(NOT run_state STREQUAL "complete")
    message(FATAL_ERROR "Expected run_state 'complete', got '${run_state}'")
endif()

string(JSON trial_count LENGTH "${result}" trials)
if(NOT trial_count EQUAL 9)
    message(FATAL_ERROR "Expected 9 trials, got ${trial_count}")
endif()

set(invalid_count 0)
set(invalid_details "")
math(EXPR last_idx "${trial_count} - 1")
foreach(idx RANGE 0 ${last_idx})
    string(JSON trial_status GET "${result}" trials ${idx} status)
    if(trial_status STREQUAL "invalid")
        math(EXPR invalid_count "${invalid_count} + 1")
        string(JSON tid GET "${result}" trials ${idx} trial_id)
        string(JSON reason GET "${result}" trials ${idx} reason)
        string(JSON err_type TYPE "${result}" trials ${idx} error)
        set(err_msg "")
        if(err_type STREQUAL "OBJECT")
            string(JSON err_msg GET "${result}" trials ${idx} error message)
        endif()
        string(APPEND invalid_details "  - ${tid}: reason=${reason} message=${err_msg}\n")
    endif()
endforeach()

if(run_rc EQUAL 0)
    if(NOT invalid_count EQUAL 0)
        message(FATAL_ERROR
            "quantleak reliability exited 0 despite ${invalid_count} invalid trial(s):\n${invalid_details}")
    endif()
elseif(run_rc EQUAL 1)
    if(invalid_count EQUAL 0)
        message(FATAL_ERROR
            "quantleak reliability exited 1 with 0 invalid trials\n"
            "stdout:\n${run_stdout}\nstderr:\n${run_stderr}")
    else()
        message(FATAL_ERROR
            "quantleak reliability exited 1 due to ${invalid_count} invalid trial(s):\n${invalid_details}"
            "stderr:\n${run_stderr}")
    endif()
else()
    message(FATAL_ERROR
        "quantleak reliability exited with unexpected status ${run_rc}\n"
        "stdout:\n${run_stdout}\nstderr:\n${run_stderr}")
endif()

if(NOT run_stderr MATCHES "DELIBERATELY UNSAFE")
    message(FATAL_ERROR "Expected broken-mode warning banner on stderr, got:\n${run_stderr}")
endif()
if(NOT run_stdout MATCHES "DELIBERATELY UNSAFE")
    message(FATAL_ERROR "Expected DELIBERATELY UNSAFE marker in stdout summary, got:\n${run_stdout}")
endif()
