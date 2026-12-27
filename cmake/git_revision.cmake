# Runs on every build so the recorded revision cannot go stale after a commit.
# Expects SOURCE_DIR and OUTPUT.
set(revision "")
set(dirty 0)
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse --show-toplevel
        WORKING_DIRECTORY "${SOURCE_DIR}" OUTPUT_VARIABLE root
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE status)
    # A source archive unpacked inside another repository must not report that one.
    file(REAL_PATH "${SOURCE_DIR}" source)
    if(status EQUAL 0)
        file(REAL_PATH "${root}" root_real)
    else()
        set(root_real "")
    endif()
    if(status EQUAL 0 AND root_real STREQUAL source)
        execute_process(COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
            WORKING_DIRECTORY "${SOURCE_DIR}" OUTPUT_VARIABLE revision
            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=no
            WORKING_DIRECTORY "${SOURCE_DIR}" OUTPUT_VARIABLE changes ERROR_QUIET)
        if(changes)
            set(dirty 1)
        endif()
    endif()
endif()
if(revision STREQUAL "" AND EXISTS "${SOURCE_DIR}/SOURCE_REVISION")
    file(STRINGS "${SOURCE_DIR}/SOURCE_REVISION" _rev_lines ENCODING UTF-8)
    set(_file_commit "")
    set(_file_dirty_raw "")
    foreach(_line IN LISTS _rev_lines)
        if(_line MATCHES "^commit=([0-9a-fA-F]+)$")
            string(TOLOWER "${CMAKE_MATCH_1}" _candidate)
            string(LENGTH "${_candidate}" _candidate_len)
            if(_candidate_len EQUAL 40)
                set(_file_commit "${_candidate}")
            endif()
        elseif(_line MATCHES "^dirty=(true|false|1|0)$")
            set(_file_dirty_raw "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    if(NOT _file_commit STREQUAL "")
        set(revision "${_file_commit}")
        if(_file_dirty_raw STREQUAL "false" OR _file_dirty_raw STREQUAL "0")
            set(dirty 0)
        else()
            set(dirty 1)
        endif()
    endif()
endif()
file(CONFIGURE OUTPUT "${OUTPUT}" CONTENT
"#define QUANTLEAK_GIT_REVISION \"${revision}\"
#define QUANTLEAK_GIT_DIRTY ${dirty}
" @ONLY)
