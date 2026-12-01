#!/usr/bin/env bash
# Section 5 Specified condition: the Standard input followed by one statement per annotated decision
# (data/specified_inputs/), budget of 10 tool calls. Feeds Figure 4, Tables 8-10 and Section 5.2.
# Four BIRD questions have no Specified input and are not run.
#
#   experiments/run_specified.sh
#   experiments/run_specified.sh --models gpt55 --datasets beaver
source "$(dirname "$0")/lib.sh"
parse_args "$@"
run_agent specified 10
