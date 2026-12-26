#!/usr/bin/env bash
# Start the Qwen4-35B-A3B vLLM-Ascend service on loopback using the extracted
# official userspace. The host driver and image files are read-only inputs.
set -euo pipefail

ROOTFS="${Q4_ROOTFS:-/data/vllm-ascend/rootfs}"
PROOT="${Q4_PROOT:-/data/ascend-rsi/bin/proot}"
MODEL="${Q4_MODEL:-/data/models/Qwen4-35B-A3B-w4a8}"
PORT="${Q4_PORT:-8000}"
export Q4_MODEL="$MODEL" Q4_PORT="$PORT"

exec "$PROOT" -R "$ROOTFS" \
  -b /dev:/dev \
  -b /proc:/proc \
  -b /sys:/sys \
  -b /dev/shm:/dev/shm \
  -b /data:/data \
  -b /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -b /usr/local/dcmi:/usr/local/dcmi \
  -b /etc/hosts:/etc/hosts \
  -w /workspace \
  /bin/bash -lc '
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi="${ATB_CXX_ABI:-1}"

export VLLM_USE_MODELSCOPE=False
export ASCEND_RT_VISIBLE_DEVICES=0
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1

exec vllm serve "$Q4_MODEL" \
  --host 127.0.0.1 \
  --port "$Q4_PORT" \
  --served-model-name Qwen4-35B-A3B \
  --trust-remote-code \
  --quantization ascend \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --engram-config "{\"cpu_offload\":true,\"dp_shared_memory\":false}" \
  --enforce-eager
'
