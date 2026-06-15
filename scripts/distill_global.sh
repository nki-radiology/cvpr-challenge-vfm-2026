#!/bin/bash
#
# Submit a single-node multi-GPU (DDP via torchrun) SLURM job that trains the
# global VLA distillation head. All paths and job parameters are configurable
# via flags or environment variables.
#
# Usage:
#   ./distill_global.sh --grid-dirs DIRS --spectre-dirs DIRS --output-dir DIR [options]
#
# Options (flag / env var / default):
#   --grid-dirs    GRID_DIRS    (required)  Comma-separated TAP-CT grid dirs
#   --spectre-dirs SPECTRE_DIRS (required)  Comma-separated SPECTRE embedding dirs
#   --output-dir   OUTPUT_DIR   (required)  Checkpoint directory
#   --val-stems    VAL_STEMS    (unset)     Optional held-out stem list file
#   --project-dir  PROJECT_DIR  (cwd)       Repo root holding .venv
#   --log-dir      LOG_DIR      <project>/joblogs
#   --job-name     JOB_NAME     distill_global
#   --gpus         GPUS         2           GPUs per node (DDP world size)
#   --crop-depth   CROP_DEPTH   48
#   --hidden-dim   HIDDEN_DIM   384
#   --batch-size   BATCH_SIZE   32
#   --epochs       EPOCHS       100
#   --lr           LR           1e-3
#   --num-workers  NUM_WORKERS  8
#   --partition    PARTITION    a6000
#   --qos          QOS          a6000_qos
#   --nodelist     NODELIST     (unset)     Optional --nodelist constraint
#   --time         TIME_LIMIT   7-00:00:00
#   --cpus         CPUS         12
#   --mem          MEM          64G

set -euo pipefail

# Defaults (overridable by env var, then by flag)
GRID_DIRS="${GRID_DIRS:-}"
SPECTRE_DIRS="${SPECTRE_DIRS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
VAL_STEMS="${VAL_STEMS:-}"
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
LOG_DIR="${LOG_DIR:-}"
JOB_NAME="${JOB_NAME:-distill_global}"
GPUS="${GPUS:-2}"
CROP_DEPTH="${CROP_DEPTH:-48}"
HIDDEN_DIM="${HIDDEN_DIM:-384}"
BATCH_SIZE="${BATCH_SIZE:-32}"
EPOCHS="${EPOCHS:-100}"
LR="${LR:-1e-3}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PARTITION="${PARTITION:-a6000}"
QOS="${QOS:-a6000_qos}"
NODELIST="${NODELIST:-}"
TIME_LIMIT="${TIME_LIMIT:-7-00:00:00}"
CPUS="${CPUS:-12}"
MEM="${MEM:-64G}"

usage() {
    sed -n '2,45p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --grid-dirs)    GRID_DIRS="$2";    shift 2 ;;
        --spectre-dirs) SPECTRE_DIRS="$2"; shift 2 ;;
        --output-dir)   OUTPUT_DIR="$2";   shift 2 ;;
        --val-stems)    VAL_STEMS="$2";    shift 2 ;;
        --project-dir)  PROJECT_DIR="$2";  shift 2 ;;
        --log-dir)      LOG_DIR="$2";      shift 2 ;;
        --job-name)     JOB_NAME="$2";     shift 2 ;;
        --gpus)         GPUS="$2";         shift 2 ;;
        --crop-depth)   CROP_DEPTH="$2";   shift 2 ;;
        --hidden-dim)   HIDDEN_DIM="$2";   shift 2 ;;
        --batch-size)   BATCH_SIZE="$2";   shift 2 ;;
        --epochs)       EPOCHS="$2";       shift 2 ;;
        --lr)           LR="$2";           shift 2 ;;
        --num-workers)  NUM_WORKERS="$2";  shift 2 ;;
        --partition)    PARTITION="$2";    shift 2 ;;
        --qos)          QOS="$2";          shift 2 ;;
        --nodelist)     NODELIST="$2";     shift 2 ;;
        --time)         TIME_LIMIT="$2";   shift 2 ;;
        --cpus)         CPUS="$2";         shift 2 ;;
        --mem)          MEM="$2";          shift 2 ;;
        -h|--help)      usage 0 ;;
        *) echo "Unknown argument: $1" >&2; usage 1 ;;
    esac
done

# Validate required args
if [[ -z "${GRID_DIRS}" || -z "${SPECTRE_DIRS}" || -z "${OUTPUT_DIR}" ]]; then
    echo "Error: --grid-dirs, --spectre-dirs and --output-dir are required." >&2
    usage 1
fi
if [[ ! -d "${PROJECT_DIR}/.venv" ]]; then
    echo "Error: no .venv found in project dir: ${PROJECT_DIR}" >&2
    exit 1
fi

LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/joblogs}"

# Optional --val-stems arg only when provided
VAL_STEMS_ARG=""
if [[ -n "${VAL_STEMS}" ]]; then
    VAL_STEMS_ARG="--val-stems \"${VAL_STEMS}\""
fi

# Optional --nodelist line only when requested
NODELIST_LINE=""
if [[ -n "${NODELIST}" ]]; then
    NODELIST_LINE="#SBATCH --nodelist=${NODELIST}"
fi

JOB_ID=$(sbatch --parsable <<EOF
#!/bin/bash
#SBATCH -t ${TIME_LIMIT}
#SBATCH --partition=${PARTITION}
#SBATCH --qos=${QOS}
${NODELIST_LINE}
#SBATCH --job-name="${JOB_NAME}"
#SBATCH --ntasks=1
#SBATCH --gres=gpu:${GPUS}
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEM}
#SBATCH -o ${LOG_DIR}/${JOB_NAME}_%j.out
#SBATCH -e ${LOG_DIR}/${JOB_NAME}_%j.err

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
cd ${PROJECT_DIR}
source .venv/bin/activate

torchrun --standalone --nproc_per_node=${GPUS} \
    -m cvpr_challenge_vfm.distillation.global \
    --grid-dirs "${GRID_DIRS}" \
    --spectre-dirs "${SPECTRE_DIRS}" \
    --output-dir "${OUTPUT_DIR}" \
    ${VAL_STEMS_ARG} \
    --crop-depth ${CROP_DEPTH} \
    --hidden-dim ${HIDDEN_DIM} \
    --batch-size ${BATCH_SIZE} \
    --epochs ${EPOCHS} \
    --lr ${LR} \
    --num-workers ${NUM_WORKERS}

echo "Done: \$(date)"
EOF
)

echo "Global distillation submitted: job ${JOB_ID}"
echo "  grids:    ${GRID_DIRS}"
echo "  spectre:  ${SPECTRE_DIRS}"
echo "  output:   ${OUTPUT_DIR}"
echo "  logs:     ${LOG_DIR}"
echo "  gpus:     ${GPUS}"
