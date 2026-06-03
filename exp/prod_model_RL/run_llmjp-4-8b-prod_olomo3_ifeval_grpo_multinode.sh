#!/usr/bin/env bash
#PBS -P gcg51557
#PBS -q rt_HF
#PBS -N 0316_llm-jp-4-RL-prompt-legacy
#PBS -l select=4
#PBS -l walltime=168:00:00
#PBS -j oe
#PBS -o logs/
#PBS -e logs/

# マルチノード版 OLMo3踏襲 純粋 GRPO (IFEval / instruction-following)。
# run_llmjp-4-8b-prod_olomo3_math_multinode.sh の IFEval 版 (math GRPO と同設定)。
#
# 構成:
#   - エントリポイント verl.trainer.main_ppo (RayPPOTrainer)。
#   - GRPO advantage (algorithm.adv_estimator=grpo)。DAPO の dynamic sampling
#     (filter_groups) / over-sampling (gen_batch_size) / clip-higher / dapo
#     reward_manager は使わない。
#   - reward は rewards/ifeval_verifier.py の compute_score をデフォルト
#     reward_manager 経由で使用。
# select=N でノード数を変更可能


# 使用コマンド
#  qsub -v RTYPE=rt_HF,MY_N=8,NUM_PROMPTS=64,MINI_BATCH_SIZE=64,ADV_NORM=mean exp/prod_model_RL/run_llmjp-4-8b-prod_olomo3_ifeval_grpo_multinode.sh

set -xeuo pipefail

echo "Current directory: $(pwd)"
cd "${PBS_O_WORKDIR:-$(pwd)}"
echo "Current directory: $(pwd)"

mkdir -p logs
LIVE_LOG="logs/${PBS_JOBID:-manual.$(date +%Y%m%d%H%M%S)}.live.log"
export PYTHONUNBUFFERED=1
if command -v stdbuf >/dev/null 2>&1; then
    exec > >(stdbuf -oL -eL tee -a "${LIVE_LOG}") 2>&1
else
    exec > >(tee -a "${LIVE_LOG}") 2>&1
fi
echo "[INFO] Live log: ${LIVE_LOG}"

module reset
module load cuda/12.2/12.2.2
unset CUDA_VISIBLE_DEVICES

export VLLM_USE_V1=1
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export RAY_TMPDIR="${TMPDIR:-/tmp}/ray"
mkdir -p "${RAY_TMPDIR}"
source .venv/bin/activate

source ./.env
export WANDB_ENTITY=Research_00
echo "WANDB_API_KEY: ${WANDB_API_KEY:0:6}..."
echo "WANDB_ENTITY: ${WANDB_ENTITY}"

# --- Rayマルチノードクラスタ起動 ---
GPUS_PER_NODE=8
source exp/prod_model_RL/lib/ray_multinode.sh
trap cleanup_ray_cluster EXIT
setup_ray_cluster

# --- 学習設定 ---
MODEL_PATH=model/llm-jp-4-8b-thinking
TRAIN_FILE=data/Dolci-Think-RL-7B-instruct-following/train.parquet
VAL_FILE_PATHS=(
    data/IFEval/test.parquet
)
VAL_FILES_ARG='[data/IFEval/test.parquet]'
REWARD_FILE=rewards/ifeval_reward.py

for required_path in "${MODEL_PATH}/config.json" "${TRAIN_FILE}" "${VAL_FILE_PATHS[@]}" "${REWARD_FILE}"; do
    if [[ ! -f "${required_path}" ]]; then
        echo "[ERROR] required file not found: ${required_path}" >&2
        exit 1
    fi
done

# --- GRPO advantage 正規化方式 ---
# ADV_NORM=mean : グループ平均のみ減算 (mean only, Dr.GRPO 系)  -> norm_adv_by_std_in_grpo=False
# ADV_NORM=std  : (r - mean) / (std + eps) (オリジナル GRPO)     -> norm_adv_by_std_in_grpo=True
ADV_NORM="${ADV_NORM:-mean}"
case "${ADV_NORM}" in
    mean) NORM_ADV_BY_STD=False; loss_agg_mode="token-mean"; loss_scale_factor=32768 ;;
    std)  NORM_ADV_BY_STD=True;  loss_agg_mode="token-mean";             loss_scale_factor=32768 ;;
    *) echo "[ERROR] ADV_NORM must be 'mean' or 'std', got '${ADV_NORM}'" >&2; exit 1 ;;
esac
echo "[INFO] GRPO advantage normalization: ADV_NORM=${ADV_NORM} (norm_adv_by_std_in_grpo=${NORM_ADV_BY_STD})"

project_name='0316_llm-jp-4-RL'
exp_name="${EXP_NAME:-${MODEL_PATH##*/}-GRPO-Olmo3-IFEval-adv${ADV_NORM}-${NNODES}node-$(date +%Y%m%d)}-val-IFEval"

VAL_DUMP_DIR="outputs/val/${exp_name}"
mkdir -p "${VAL_DUMP_DIR}"

# train 中の rollout dump は巨大になりうるため opt-in。
# SAVE_TRAIN_ROLLOUTS=1 なら outputs/rollout/${exp_name} に保存する。
# TRAIN_ROLLOUT_DUMP_DIR=/path を指定した場合はそのディレクトリに保存する。
SAVE_TRAIN_ROLLOUTS="${SAVE_TRAIN_ROLLOUTS:-0}"
TRAIN_ROLLOUT_DUMP_DIR="${TRAIN_ROLLOUT_DUMP_DIR:-}"
if [[ "${SAVE_TRAIN_ROLLOUTS}" == "1" && -z "${TRAIN_ROLLOUT_DUMP_DIR}" ]]; then
    TRAIN_ROLLOUT_DUMP_DIR="outputs/rollout/${exp_name}"
fi
TRAIN_ROLLOUT_DUMP_ARGS=()
if [[ -n "${TRAIN_ROLLOUT_DUMP_DIR}" ]]; then
    mkdir -p "${TRAIN_ROLLOUT_DUMP_DIR}"
    TRAIN_ROLLOUT_DUMP_ARGS=(trainer.rollout_data_dir="${TRAIN_ROLLOUT_DUMP_DIR}")
    echo "[INFO] train rollout dump: ${TRAIN_ROLLOUT_DUMP_DIR}"
else
    echo "[INFO] train rollout dump: disabled"
fi



N="${MY_N:-8}"
NUM_PROMPTS="${NUM_PROMPTS:-64}"
ENT=1e-3
LR="${LR:-1e-6}"
MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-64}"
BS=$((${N} * ${NUM_PROMPTS}))
MBS=$((${N} * ${MINI_BATCH_SIZE}))

# GRPO は max_response_length として渡すのみ (overlong reward shaping なし)
MAX_RESP_LEN=32768


# --- 学習実行 ---
# エントリポイントは verl.trainer.main_ppo (RayPPOTrainer)。純粋 GRPO (DAPO の動的サンプリング/clip-higher/dapo reward_manager は使わない)。
python3 -m verl.trainer.main_ppo \
    trainer.val_metrics.pass_at_k=true \
    +ray_kwargs.ray_init.address="${RAY_ADDRESS}" \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=${NORM_ADV_BY_STD} \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.loss_scale_factor=${loss_scale_factor} \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${VAL_FILES_ARG}" \
    data.train_batch_size=${NUM_PROMPTS} \
    data.max_prompt_length=2048 \
    data.max_response_length=${MAX_RESP_LEN} \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.rollout.max_model_len=36864 \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.calculate_entropy=True \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.90 \
    actor_rollout_ref.rollout.n=${N} \
    actor_rollout_ref.rollout.val_kwargs.n=8 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.temperature=1.0 \
    reward.custom_reward_function.path="${REWARD_FILE}" \
    reward.custom_reward_function.name=compute_score \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=${GPUS_PER_NODE} \
    trainer.nnodes=${NNODES} \
    trainer.val_before_train=True \
    trainer.save_freq=${SAVE_FREQ:-10} \
    trainer.test_freq=${TEST_FREQ:-20} \
    trainer.log_val_generations=60 \
    trainer.validation_data_dir="${VAL_DUMP_DIR}" \
    "${TRAIN_ROLLOUT_DUMP_ARGS[@]}" \
    trainer.total_training_steps=1500 "$@"

echo "[INFO] Training finished."
