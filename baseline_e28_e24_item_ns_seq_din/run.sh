#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- E28: E24 + Item-NS Query Local Target Attention (DIN) ----
# Goal: keep E24's dense Clip(99%) + Log1p + SplitUserDenseTokenizer pipeline
# and baseline hyperparameters. The model additionally uses item NS tokens as
# target queries over all encoded user behavior tokens, then concatenates the
# aggregated local interest with HyFormer's global output before classification.
#
# Base E17: RankMixer + UTC+8 calendar-time NS token.
# With split dense, use 4 user NS + 2 item NS + 3 user dense + 1 time token
# and 2 query tokens: T = 2*4 + 10 = 18, so d_model is set to 72.
python3 -u "${SCRIPT_DIR}/train.py" \
    --amp \
    --amp_dtype bf16 \
    --d_model 72 \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 4 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    "$@"

# ---- Alternative config: GroupNSTokenizer driven by ns_groups.json ----
# Uses feature grouping from ns_groups.json (7 user groups + 4 item groups).
# Split dense adds three user-dense tokens, so recompute d_model/T before using
# this alternative group-token config.
# To switch, comment out the block above and uncomment the block below.
#
# python3 -u "${SCRIPT_DIR}/train.py" \
#     --ns_tokenizer_type group \
#     --ns_groups_json "${SCRIPT_DIR}/ns_groups.json" \
#     --num_queries 1 \
#     --emb_skip_threshold 1000000 \
#     --num_workers 8 \
#     "$@"
