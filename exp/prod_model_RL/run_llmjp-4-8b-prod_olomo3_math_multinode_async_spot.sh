#!/usr/bin/env bash
#PBS -P gcg51557
#PBS -q rt_HF
#PBS -N 0316_llm-jp-4-RL-prompt-legacy
#PBS -l select=4
#PBS -l walltime=168:00:00
#PBS -j oe
#PBS -o logs/
#PBS -e logs/

# OLMo3-style Math GRPO with VERL fully_async_policy.
#
# Default layout for select=4:
#   trainer/actor update: 1 node
#   rollout generation:   3 nodes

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

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_TRACE_BUFFER_SIZE=1048576
if [[ "${PYTORCH_CUDA_ALLOC_CONF:-}" == *"expandable_segments:True"* ]]; then
    echo "[WARN] PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF} is incompatible with vLLM CuMemAllocator; unsetting it." >&2
    unset PYTORCH_CUDA_ALLOC_CONF
fi

# --- reward verifier 選択 ---
# REWARD_VERIFIER=math_verify : math_verify ベース (rewards/math_verify_verifier.py, 既定)
# REWARD_VERIFIER=legacy      : 旧 MathVerifier (rewards/ground_truth_utils.py)
# rewards/math_reward.py が import 時にこの環境変数を読むため、学習プロセス起動前に export する。
export REWARD_VERIFIER="${REWARD_VERIFIER:-math_verify}"
case "${REWARD_VERIFIER}" in
    math_verify|legacy) ;;
    *) echo "[ERROR] REWARD_VERIFIER must be 'math_verify' or 'legacy', got '${REWARD_VERIFIER}'" >&2; exit 1 ;;
esac
echo "[INFO] reward verifier: REWARD_VERIFIER=${REWARD_VERIFIER}"


# --- Rayマルチノードクラスタ起動 ---
GPUS_PER_NODE=8
source exp/prod_model_RL/lib/ray_multinode.sh
trap cleanup_ray_cluster EXIT
setup_ray_cluster

# --- 学習設定 ---
MODEL_PATH=model/llm-jp-4-8b-thinking

# --- GRPO advantage 正規化方式 ---
# ADV_NORM=mean : グループ平均のみ減算 (mean only, Dr.GRPO 系)  -> norm_adv_by_std_in_grpo=False
# ADV_NORM=std  : (r - mean) / (std + eps) (オリジナル GRPO)     -> norm_adv_by_std_in_grpo=True
ADV_NORM="${ADV_NORM:-std}"
case "${ADV_NORM}" in
    mean) NORM_ADV_BY_STD=False; loss_agg_mode="seq-mean-token-sum-norm"; loss_scale_factor=32768 ;;
    std)  NORM_ADV_BY_STD=True;  loss_agg_mode="token-mean";             loss_scale_factor=32768 ;;
    *) echo "[ERROR] ADV_NORM must be 'mean' or 'std', got '${ADV_NORM}'" >&2; exit 1 ;;
esac
echo "[INFO] GRPO advantage normalization: ADV_NORM=${ADV_NORM} (norm_adv_by_std_in_grpo=${NORM_ADV_BY_STD})"

N=${MY_N}
ENT=1e-3
LR="${LR:-1e-6}"
MINI_BATCH_SIZE=${MINI_BATCH_SIZE}

# --- Fully async resource split ---
TRAINER_NNODES="${TRAINER_NNODES:-1}"
ROLLOUT_NNODES="${ROLLOUT_NNODES:-$((NNODES - TRAINER_NNODES))}"
if (( TRAINER_NNODES < 1 || ROLLOUT_NNODES < 1 || TRAINER_NNODES + ROLLOUT_NNODES > NNODES )); then
    echo "[ERROR] invalid node split: NNODES=${NNODES}, TRAINER_NNODES=${TRAINER_NNODES}, ROLLOUT_NNODES=${ROLLOUT_NNODES}" >&2
    exit 1
fi

ASYNC_REQUIRE_BATCHES="${ASYNC_REQUIRE_BATCHES:-1}"
ASYNC_TRIGGER_PARAMETER_SYNC_STEP="${ASYNC_TRIGGER_PARAMETER_SYNC_STEP:-1}"
ASYNC_STALENESS_THRESHOLD="${ASYNC_STALENESS_THRESHOLD:-0.1}"
ASYNC_PARTIAL_ROLLOUT="${ASYNC_PARTIAL_ROLLOUT:-True}"
# bypass_mode=True: old_log_prob = vLLM rollout_log_probs (安価だが数値レンジ差で重要度比に系統バイアス→学習劣化)
# bypass_mode=False: actorでold_log_probを再計算(sync相当の不偏設定)。Phase1の学習修正でFalse既定。
ASYNC_BYPASS_MODE="${ASYNC_BYPASS_MODE:-False}"

TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-1500}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-15}"
ASYNC_ROLLOUT_PROMPT_MULTIPLIER="${ASYNC_ROLLOUT_PROMPT_MULTIPLIER:-1}"
# FullyAsyncTrainer fetches ppo_mini_batch_size * require_batches prompt groups per local update.
TOTAL_ROLLOUT_STEPS="${TOTAL_ROLLOUT_STEPS:-$((MINI_BATCH_SIZE * ASYNC_REQUIRE_BATCHES * ASYNC_TRIGGER_PARAMETER_SYNC_STEP * TOTAL_TRAINING_STEPS * ASYNC_ROLLOUT_PROMPT_MULTIPLIER))}"

ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.80}"
# model.embed_tokens.weight is about 1536 MiB, so the sync bucket must be larger.
UPDATE_WEIGHTS_BUCKET_MEGABYTES="${UPDATE_WEIGHTS_BUCKET_MEGABYTES:-2048}"

echo "[INFO] fully async split: trainer=${TRAINER_NNODES} node(s), rollout=${ROLLOUT_NNODES} node(s)"
echo "[INFO] fully async params: require_batches=${ASYNC_REQUIRE_BATCHES} trigger_sync=${ASYNC_TRIGGER_PARAMETER_SYNC_STEP} staleness=${ASYNC_STALENESS_THRESHOLD} partial_rollout=${ASYNC_PARTIAL_ROLLOUT} bypass_mode=${ASYNC_BYPASS_MODE}"
echo "[INFO] rollout memory: gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION} update_weights_bucket_megabytes=${UPDATE_WEIGHTS_BUCKET_MEGABYTES}"
echo "[INFO] rollout.total_rollout_steps=${TOTAL_ROLLOUT_STEPS} (generated prompt budget)"

project_name='0316_llm-jp-4-RL'
# bypass_mode で old_log_prob の取り方が変わる(学習挙動が別物)ので exp_name に明示
case "${ASYNC_BYPASS_MODE}" in
    True|true)   BYPASS_TAG="bypass" ;;   # rollout_log_probs流用(旧設定)
    *)           BYPASS_TAG="recomplp" ;; # actorでold_log_prob再計算(Phase1既定)
esac
exp_name="${EXP_NAME:-${MODEL_PATH##*/}-FullyAsyncGRPO-Olmo3-Math-adv${ADV_NORM}-${REWARD_VERIFIER}-${BYPASS_TAG}-${TRAINER_NNODES}t${ROLLOUT_NNODES}r-$(date +%Y%m%d)-spot}"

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


# --- 学習実行 ---
python3 -m verl.experimental.fully_async_policy.fully_async_main \
    trainer.val_metrics.pass_at_k=true \
    +ray_kwargs.ray_init.address="${RAY_ADDRESS}" \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=${NORM_ADV_BY_STD} \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.loss_scale_factor=${loss_scale_factor} \
    actor_rollout_ref.hybrid_engine=False \
    data.train_files=data/Dolci-Think-RL-7B-math/train.parquet \
    data.val_files='[data/AIME2024/test.parquet,data/AIME2025/test.parquet,data/AIME2026/test.parquet]' \
    data.train_batch_size=0 \
    data.gen_batch_size=1 \
    data.max_prompt_length=2048 \
    data.max_response_length=32768 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.rollout.max_model_len=36864 \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=${LR} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${UPDATE_WEIGHTS_BUCKET_MEGABYTES} \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.calculate_entropy=True \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.use_rollout_log_probs=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION} \
    actor_rollout_ref.rollout.n=${N} \
    actor_rollout_ref.rollout.max_num_batched_tokens=36864 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.val_kwargs.n=8 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.temperature=1.0 \
    reward.custom_reward_function.path=rewards/math_reward.py \
    reward.custom_reward_function.name=compute_score \
    algorithm.use_kl_in_reward=False \
    algorithm.rollout_correction.bypass_mode=${ASYNC_BYPASS_MODE} \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node=${GPUS_PER_NODE} \
    trainer.nnodes=${TRAINER_NNODES} \
    rollout.n_gpus_per_node=${GPUS_PER_NODE} \
    rollout.nnodes=${ROLLOUT_NNODES} \
    rollout.n=${N} \
    rollout.total_rollout_steps=${TOTAL_ROLLOUT_STEPS} \
    trainer.val_before_train=True \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.log_val_generations=60 \
    trainer.validation_data_dir="${VAL_DUMP_DIR}" \
    "${TRAIN_ROLLOUT_DUMP_ARGS[@]}" \
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS} \
    trainer.total_epochs=${TOTAL_EPOCHS} \
    async_training.staleness_threshold=${ASYNC_STALENESS_THRESHOLD} \
    async_training.trigger_parameter_sync_step=${ASYNC_TRIGGER_PARAMETER_SYNC_STEP} \
    async_training.require_batches=${ASYNC_REQUIRE_BATCHES} \
    async_training.partial_rollout=${ASYNC_PARTIAL_ROLLOUT} \
    "$@"

echo "[INFO] Training finished."
