# Runs the CLI in a failure mode and asserts both a non-zero exit status and the
# expected machine-readable error code in stderr/stdout.
#
# Inputs:
#   MODE     bad_model | bad_option
#   CLI      path to kasalix-engine
#   MODEL    path to a fixture model
#   EXPECTED expected substring (error code name)

if(MODE STREQUAL "bad_model")
  set(ARGS inspect --model "${MODEL}")
elseif(MODE STREQUAL "bad_option")
  # Since 2.0.0 --temperature is a real setting; an *out-of-range* value must still be
  # rejected rather than clamped silently.
  set(ARGS run --model "${MODEL}" --prompt "hi" --temperature 20)
else()
  message(FATAL_ERROR "unknown MODE '${MODE}'")
endif()

execute_process(
  COMMAND "${CLI}" ${ARGS}
  RESULT_VARIABLE result
  OUTPUT_VARIABLE out
  ERROR_VARIABLE err)

if(result EQUAL 0)
  message(FATAL_ERROR "expected a non-zero exit status; output:\n${out}\n${err}")
endif()

set(combined "${out}${err}")
string(FIND "${combined}" "${EXPECTED}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "expected '${EXPECTED}' in output:\n${combined}")
endif()

message(STATUS "failed as expected (exit ${result}) with '${EXPECTED}'")
