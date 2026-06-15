#!/bin/bash
#
# Submit a SLURM array job that extracts TAP-CT patch grids from a directory
# of NIfTI scans. All paths and job parameters are configurable via flags or
# environment variables.
#
# Usage:
#   ./extract_tapct_grids.sh --input-dir DIR --output-dir DIR [options]
#
# Options (flag / env var / default):
#   --input-dir    INPUT_DIR    (required)  Directory of *.nii.gz scans
#   --output-dir   OUTPUT_DIR   (required)  Destination for .npz grids
#   --project-dir  PROJECT_DIR  (cwd)       Repo root holding .venv
#   --log-dir      LOG_DIR      <project>/joblogs
#   --num-parts    NUM_PARTS    4           Array tasks (data sharded by part-id)
#   --job-name     JOB_NAME     tapct_grids
#   --target-xy    TARGET_XY    224
#   --partition    PARTITION    a6000
#   --qos          QOS          a6000_qos
#   --nodelist     NODELIST     (unset)     Optional --nodelist constraint
#   --time         TIME_LIMIT   7-00:00:00
#   --cpus         CPUS         12
#   --mem          MEM          64G

set -euo pipefail

# Defaults (overridable by env var, then by flag)
INPUT_DIR="${INPUT_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
LOG_DIR="${LOG_DIR:-}"
NUM_PARTS="${NUM_PARTS:-4}"
JOB_NAME="${JOB_NAME:-tapct_grids}"
TARGET_XY="${TARGET_XY:-224}"
PARTITION="${PARTITION:-a6000}"
QOS="${QOS:-a6000_qos}"
NODELIST="${NODELIST:-}"
TIME_LIMIT="${TIME_LIMIT:-7-00:00:00}"
CPUS="${CPUS:-12}"
MEM="${MEM:-64G}"

usage() {
    sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input-dir)   INPUT_DIR="$2";   shift 2 ;;
        --output-dir)  OUTPUT_DIR="$2";  shift 2 ;;
        --project-dir) PROJECT_DIR="$2"; shift 2 ;;
        --log-dir)     LOG_DIR="$2";     shift 2 ;;
        --num-parts)   NUM_PARTS="$2";   shift 2 ;;
        --job-name)    JOB_NAME="$2";    shift 2 ;;
        --target-xy)   TARGET_XY="$2";   shift 2 ;;
        --partition)   PARTITION="$2";   shift 2 ;;
        --qos)         QOS="$2";         shift 2 ;;
        --nodelist)    NODELIST="$2";    shift 2 ;;
        --time)        TIME_LIMIT="$2";  shift 2 ;;
        --cpus)        CPUS="$2";        shift 2 ;;
        --mem)         MEM="$2";         shift 2 ;;
        -h|--help)     usage 0 ;;
        *) echo "Unknown argument: $1" >&2; usage 1 ;;
    esac
done

# Validate required paths
if [[ -z "${INPUT_DIR}" || -z "${OUTPUT_DIR}" ]]; then
    echo "Error: --input-dir and --output-dir are required." >&2
    usage 1
fi
if [[ ! -d "${INPUT_DIR}" ]]; then
    echo "Error: input dir does not exist: ${INPUT_DIR}" >&2
    exit 1
fi
if [[ ! -d "${PROJECT_DIR}/.venv" ]]; then
    echo "Error: no .venv found in project dir: ${PROJECT_DIR}" >&2
    exit 1
fi

LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/joblogs}"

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
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=${CPUS}
#SBATCH --mem=${MEM}
#SBATCH --array=0-$((NUM_PARTS - 1))
#SBATCH -o ${LOG_DIR}/${JOB_NAME}_%A_%a.out
#SBATCH -e ${LOG_DIR}/${JOB_NAME}_%A_%a.err

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
cd ${PROJECT_DIR}
source .venv/bin/activate

python "cvpr_challenge_vfm/extraction/tapct_extract.py" \
    --input-dir "${INPUT_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --target-xy ${TARGET_XY} \
    --num-parts ${NUM_PARTS} \
    --part-id \${SLURM_ARRAY_TASK_ID}

echo "Done: \$(date)"
EOF
)

echo "Grid extraction submitted: job ${JOB_ID}"
echo "  input:   ${INPUT_DIR}"
echo "  output:  ${OUTPUT_DIR}"
echo "  logs:    ${LOG_DIR}"
echo "  parts:   ${NUM_PARTS}"
