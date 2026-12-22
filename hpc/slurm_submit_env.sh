#!/usr/bin/env bash

# Submit without inheriting OOD/parent-job variables that can silently alter
# the new allocation. The environment exported into the job is the cleaned
# environment seen by the sbatch process.
clean_sbatch() {
    local -a command=(env -u PYTHONPATH -u PYTHONHOME)
    local variable
    while IFS='=' read -r variable _; do
        if [[ "$variable" == SBATCH_* ]]; then
            command+=(-u "$variable")
        fi
    done < <(env)
    "${command[@]}" sbatch "$@"
}
