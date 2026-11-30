#!/bin/bash

# Load site paths (TERRA_*) from the git-ignored cluster_env.sh so the
# ${...} variables used in the job config resolve at submit time.
_TERRA_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$_TERRA_SCRIPTS_DIR/cluster_env.sh" ]; then
    . "$_TERRA_SCRIPTS_DIR/cluster_env.sh"
fi

set -euo pipefail

export ADVANCED_BASH_SCRIPT_PATH="/software/isg/advanced-bsub-script"

# Source the check_python.sh script to access the check_python_version function
source ${ADVANCED_BASH_SCRIPT_PATH}/check_python.sh  # Update this path to the actual location of check_python.sh

# Call the function to check Python version
check_python_version

CONFIG_FILE="$1"

# parse_config.py treats the config as literal text -- it does NOT expand
# ${...} variables (it would even mkdir a literal "${TERRA_ARTIFACTS_DIR}").
# Resolve the TERRA_* site variables (exported by cluster_env.sh, sourced
# above) into a temporary copy first, so artifact/script paths come out real.
# The model config referenced inside keeps its own ${TERRA_*} placeholders,
# which TERRA's Python config loader expands at run time.
_TERRA_EXPANDED_CONFIG="$(mktemp --suffix=.yaml)"
trap 'rm -f "$_TERRA_EXPANDED_CONFIG"' EXIT
python3 - "$CONFIG_FILE" > "$_TERRA_EXPANDED_CONFIG" <<'PYEOF'
import os, re, sys
text = open(sys.argv[1]).read()
sys.stdout.write(re.sub(r"\$\{(TERRA_[A-Z_]+)\}",
                        lambda m: os.environ.get(m.group(1), m.group(0)), text))
PYEOF

# GPU_MODEL (below) comes from the job config only, not from the environment
unset GPU_MODEL
eval $(python3 ${ADVANCED_BASH_SCRIPT_PATH}/parse_config.py "$_TERRA_EXPANDED_CONFIG")

echo "QUEUE=$QUEUE"                 # Queue name
echo "NUM_NODES=$NUM_NODES"         # Number of nodes
echo "NUM_GPUS_NODE=$NUM_GPUS_NODE"         # Number of GPUs per node
echo "NUM_PROCESSES_NODE=$NUM_PROCESSES_NODE"    # Number of processes per node
echo "MEM_NODE=$MEM_NODE"              # Memory per node in GB
echo "ENV_PATH=$ENV_PATH"              # Environment activation path
echo "NCCL_IB_DISABLE=$NCCL_IB_DISABLE"       # 0 using InfiniBand, 1 using TCP
# echo "CUDA_VERSION=$CUDA_VERSION"  # CUDA version
echo "WAREHOUSE_PATH=$WAREHOUSE_PATH"     # Artifact location (default empty)
echo "EXPERIMENT_NAME=$EXPERIMENT_NAME"       # Experiment name (default empty)
echo "RUN_NAME=$RUN_NAME"              # Run name (default empty)
echo "RUNNER_SCRIPT=$RUNNER_SCRIPT"         # Script name (default empty)
echo "OUTPUT_DIR=$OUTPUT_DIR"               # Output directory (default empty)
echo "LOG_DIR=$LOG_DIR"               # Log directory (default empty)

# GPU model (optional): GPU_MODEL in the job config (under job_requirement),
# the model name as `lshosts -gpu -w` prints it, e.g. NVIDIAH200. LSF then
# starts the job only on GPUs of that model. This script submits to a lab
# reservation, so only the reservation's hosts qualify: any of their GPUs with
# 80 GB without GPU_MODEL, and only their GPUs of that model with it (checked
# below). Only the job config sets it (GPU_MODEL is unset before parse_config
# runs); null, ~, false or an empty value mean no GPU model.
GPU_MODEL="${GPU_MODEL:-}"
# (only for the -gpu requirement below: not passed on to the job's environment)
export -n GPU_MODEL
case "$(printf '%s' "$GPU_MODEL" | tr '[:upper:]' '[:lower:]')" in
    ''|none|null|'~'|false|no|off) GPU_MODEL="" ;;
    true|yes|on)
        echo "ERROR: GPU_MODEL '$GPU_MODEL' is a YAML boolean, not a GPU model name (see lshosts -gpu -w)." >&2
        exit 1 ;;
esac
if [ -n "$GPU_MODEL" ] && ! [[ "$GPU_MODEL" =~ ^[A-Za-z0-9_.-]+$ ]]; then
    echo "ERROR: GPU_MODEL '$GPU_MODEL' is not a GPU model name (see lshosts -gpu -w)." >&2
    exit 1
fi

# "host gpu_model" for each GPU in `lshosts -gpu -w` output on stdin (the
# lines of a host's further GPUs start with a blank)
_terra_gpus() {
    awk '$1 == "HOST_NAME" { c = 0; for (i = 2; i <= NF; i++) if ($i == "gpu_model") c = i; next }
         c && NF { if (/^[ \t]/) print host, $(c - 1); else { host = $1; print host, $c } }' | sort -u
}

# LSF accepts a GPU model that no host has, and the job then pends for ever
if [ -n "$GPU_MODEL" ]; then
    if command -v lshosts > /dev/null 2>&1; then
        _TERRA_LSHOSTS_GPU="$(lshosts -gpu -w 2> /dev/null || true)"
        _TERRA_GPUS="$(_terra_gpus <<< "$_TERRA_LSHOSTS_GPU")"
        _TERRA_GPU_HOSTS="$(awk -v m="$GPU_MODEL" '($2 "") == m { print $1 }' <<< "$_TERRA_GPUS")"
        if [ -n "$_TERRA_GPU_HOSTS" ]; then
            echo "Hosts with GPU model $GPU_MODEL: $(paste -sd " " - <<< "$_TERRA_GPU_HOSTS")"
        elif [ -n "$_TERRA_GPUS" ]; then
            _TERRA_GPU_MODELS="$(awk '{ print $2 }' <<< "$_TERRA_GPUS" | sort -u)"
            echo "ERROR: no host has GPU model '$GPU_MODEL'. GPU models (lshosts -gpu -w): $(paste -sd " " - <<< "$_TERRA_GPU_MODELS")" >&2
            exit 1
        elif [ -n "$_TERRA_LSHOSTS_GPU" ]; then
            # (no gpu_model column: a whole-word match instead)
            if ! grep -qwF -- "$GPU_MODEL" <<< "$_TERRA_LSHOSTS_GPU"; then
                echo "ERROR: no host has GPU model '$GPU_MODEL' (see lshosts -gpu -w)." >&2
                exit 1
            fi
        else
            echo "WARNING: lshosts -gpu -w printed nothing: not checked that a host has GPU model $GPU_MODEL." >&2
        fi
    else
        echo "WARNING: lshosts not found: not checked that a host has GPU model $GPU_MODEL." >&2
    fi
fi

# The lab reservation of the job (#BSUB -U below)
RESERVATION="lotfollahi-training-parallel"
if [ -n "$GPU_MODEL" ]; then
    echo "WARNING: GPU_MODEL $GPU_MODEL with reservation $RESERVATION: the job can start only on the reservation's hosts that have this GPU model." >&2
    if command -v brsvs > /dev/null 2>&1 && command -v lshosts > /dev/null 2>&1; then
        # The reservation's hosts (host:used/total) in `brsvs -w`: on the line
        # that starts with its ID and the following lines that start with a blank
        _TERRA_RSV_HOSTS="$( { brsvs -w 2> /dev/null || true; } | awk -v rsv="$RESERVATION" '
            !/^[ \t]/ { in_rsv = ($1 == rsv) }
            in_rsv { for (i = 1; i <= NF; i++) if ($i ~ /^[^:\/]+:[0-9]+\/[0-9]+$/) { h = $i; sub(/:.*/, "", h); print h } }' | sort -u)"
        _TERRA_RSV_GPUS=""
        if [ -n "$_TERRA_RSV_HOSTS" ]; then
            # (unquoted: one argument per host)
            _TERRA_RSV_GPUS="$(_terra_gpus <<< "$(lshosts -gpu -w $_TERRA_RSV_HOSTS 2> /dev/null || true)")"
        fi
        _TERRA_RSV_MATCH="$(awk -v m="$GPU_MODEL" '($2 "") == m { print $1 }' <<< "$_TERRA_RSV_GPUS")"
        if [ -n "$_TERRA_RSV_MATCH" ]; then
            echo "Hosts of reservation $RESERVATION with GPU model $GPU_MODEL: $(paste -sd " " - <<< "$_TERRA_RSV_MATCH")"
        elif [ -n "$_TERRA_RSV_HOSTS" ] && [ "$(awk '{ print $1 }' <<< "$_TERRA_RSV_GPUS" | sort -u)" = "$_TERRA_RSV_HOSTS" ]; then
            # (lshosts knows every host of the reservation, and none has the model)
            _TERRA_RSV_MODELS="$(awk '{ print $2 }' <<< "$_TERRA_RSV_GPUS" | sort -u)"
            echo "ERROR: no host of reservation $RESERVATION ($(paste -sd " " - <<< "$_TERRA_RSV_HOSTS")) has GPU model $GPU_MODEL; they have $(paste -sd " " - <<< "$_TERRA_RSV_MODELS")." >&2
            echo "Submit with scripts/bsub_submit_tiger.sh (no reservation), or set a GPU_MODEL that the reservation's hosts have." >&2
            exit 1
        else
            echo "WARNING: could not read the GPU models of the hosts of reservation $RESERVATION (brsvs -w, lshosts -gpu -w): not checked that one has GPU model $GPU_MODEL." >&2
        fi
    else
        echo "WARNING: brsvs or lshosts not found: not checked that a host of reservation $RESERVATION has GPU model $GPU_MODEL." >&2
    fi
fi

GPU_REQUIREMENT="num=${NUM_GPUS_NODE}${GPU_MODEL:+:gmodel=${GPU_MODEL}}:gmem=80000:mode=exclusive_process:block=yes"
echo "GPU_REQUIREMENT=$GPU_REQUIREMENT"  # LSF -gpu requirement

export CPROFILE_FILE_NAME="${OUTPUT_DIR}/${RUN_NAME}.prof"

# Set PYTHONPYCACHEPREFIX to the experiment directory
#export PYTHONPYCACHEPREFIX="/tmp/pycache"

# Calculating Total Number of GPUs
TOTAL_NUM_GPUS=$(($NUM_NODES * $NUM_GPUS_NODE))

export TOTAL_NUM_GPUS=$TOTAL_NUM_GPUS

# Arithmetic evaluation for TOTAL_NUM_CORES
TOTAL_NUM_CORES=$(($NUM_NODES * $NUM_PROCESSES_NODE))

export TOTAL_NUM_CORES=$TOTAL_NUM_CORES

# Export environment variables for NCCL and MPI
export NCCL_DEBUG=INFO
export NCCL_TOPO_DUMP_FILE="${LOG_DIR}/nccl_topo_dump-%J.xml"
export NCCL_DEBUG_FILE="${LOG_DIR}/nccl_debug-%J.log"
# Disable NVLink-multicast (NVLS) collectives. NCCL >=2.2x enables NVLS by
# default on NVSwitch GPUs, but the cuMulticast* setup fails on this node's
# driver/fabric with "transport/nvls.cc Cuda failure 1 'invalid argument'".
# Falling back to ring/tree collectives is correct (marginally slower
# allreduce on NVSwitch nodes). Remove if the driver/NCCL combo is fixed.
export NCCL_NVLS_ENABLE=0

# Check if NCCL_IB_DISABLE is set
. "${ADVANCED_BASH_SCRIPT_PATH}/nccl_setup.sh"

#----
export TORCH_CPP_LOG_LEVEL="INFO"
#----

# Submit the job using bsub
bsub <<EOF
#BSUB -J ${EXPERIMENT_NAME}_${RUN_NAME}
#BSUB -o ${LOG_DIR}/${EXPERIMENT_NAME}_${RUN_NAME}_o.%J
#BSUB -e ${LOG_DIR}/${EXPERIMENT_NAME}_${RUN_NAME}_e.%J
#BSUB -n ${TOTAL_NUM_CORES}
#BSUB -q "${QUEUE}"
#BSUB -G s10396
#BSUB -U ${RESERVATION}
#BSUB -gpu "$GPU_REQUIREMENT"
#BSUB -M ${MEM_NODE}G
#BSUB -R "select[mem>${MEM_NODE}G] rusage[mem=${MEM_NODE}G] span[ptile=$NUM_PROCESSES_NODE]"

# Set the error handling mode to pipefail
set -euo pipefail

export NCCL_TOPO_DUMP_FILE="${LOG_DIR}/nccl_topo_dump-\${LSB_JOBID}.xml"
export NCCL_DEBUG_FILE="${LOG_DIR}/nccl_debug-\${LSB_JOBID}.log"

# Unset the variable causing the error
unset LSB_AFFINITY_HOSTFILE

# Force initialisation of module system if you are doing non standard stuff
. /usr/share/modules/init/sh
module load ISG/experimental/fg12/openmpi/5.0.4-cuda12.1-lsf

# Load CUDA
source ${ADVANCED_BASH_SCRIPT_PATH}/check_and_load_cuda.sh
check_and_load_cuda

# Set app environment
source ${ENV_PATH}/bin/activate

which python3
python3 --version

# Find the master port
. "${ADVANCED_BASH_SCRIPT_PATH}/find_master_port.sh"

# Build the -H argument for mpirun
if [ -n "\${DEEPSPEED_HOSTFILE:-}" ]; then
    . "${ADVANCED_BASH_SCRIPT_PATH}/make_hostfile.sh"
else
    . "${ADVANCED_BASH_SCRIPT_PATH}/build_mpi_host_string.sh"
fi

echo "##----------------------------------------------------"
# Check if ulimit is increased
ulimit -a
echo "##----------------------------------------------------"

${RUNNER_SCRIPT}
EOF
