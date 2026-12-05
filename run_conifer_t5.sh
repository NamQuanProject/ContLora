#!/bin/bash
# CONIFER on T5 (GainLoRA code base): trains one adapter per task with a shared frozen A, stores the density key,
# conformal threshold, temperature curve and moments after each task, and evaluates the routed bank on the test
# sets of all tasks seen so far.  Hyper-parameters per stream follow the GainLoRA/InfLoRA T5 scripts.
#
#   bash run_conifer_t5.sh <gpu_id> <t5_large_path> <stream> [tag] [extra args passed to src/run_t5.py ...]
#
#   stream: superni1 | superni2 | long3 | long4
#   examples:
#     bash run_conifer_t5.sh 0 /models/t5-large superni1
#     bash run_conifer_t5.sh 0 /models/t5-large superni1 masked --test_drop_definition True            # SNI-masked
#     bash run_conifer_t5.sh 0 /models/t5-large long3 b6 --conifer_budget 6                              # consolidation
#     bash run_conifer_t5.sh 0 /models/t5-large superni1 all --conifer_decoders consensus,top1,blend,oracle,gauss_top1,gauss_topk,gauss_blend
#
# Re-evaluating an existing run with other decoders / budgets needs no retraining: set EVAL_ONLY=1, e.g.
#     EVAL_ONLY=1 bash run_conifer_t5.sh 0 /models/t5-large superni1 conifer --conifer_decoders oracle,gauss_topk
set -eo pipefail
if (( $# < 3 )); then
  echo "usage: $0 <gpu_id> <model_path_or_id> <superni1|superni2|long3|long4> [tag] [extra args...]" >&2
  exit 2
fi
GPU=$1; MODEL=$2; STREAM=$3
shift 3
TAG=conifer
if (( $# )) && [[ $1 != --* ]]; then TAG=$1; shift; fi
EXTRA=("$@")
if [[ -e $MODEL && $MODEL != /* ]]; then MODEL="$PWD/$MODEL"; fi
cd "$(dirname "${BASH_SOURCE[0]}")"

case $STREAM in
  superni1)
    ORDER=task1572_samsum_summary,task363_sst2_polarity_classification,task1290_xsum_summarization,task181_outcome_extraction,task002_quoref_answer_generation,task1510_evalution_relation_extraction,task639_multi_woz_user_utterance_generation,task1729_personachat_generate_next,task073_commonsenseqa_answer_generation,task1590_diplomacy_text_generation,task748_glucose_reverse_cause_event_detection,task511_reddit_tifu_long_text_summarization,task591_sciq_answer_generation,task1687_sentiment140_classification,task875_emotion_classification
    CFG=configs/gen_script_superni_order1_t5_configs; METRIC=eval_rougeL_for_; R=4; BS=8; GA=4; EP=100; RUN=superni_order1_t5_$TAG ;;
  superni2)
    ORDER=task748_glucose_reverse_cause_event_detection,task073_commonsenseqa_answer_generation,task1590_diplomacy_text_generation,task639_multi_woz_user_utterance_generation,task1572_samsum_summary,task1687_sentiment140_classification,task591_sciq_answer_generation,task363_sst2_polarity_classification,task1510_evalution_relation_extraction,task1729_personachat_generate_next,task181_outcome_extraction,task511_reddit_tifu_long_text_summarization,task002_quoref_answer_generation,task1290_xsum_summarization,task875_emotion_classification
    CFG=configs/gen_script_superni_order2_t5_configs; METRIC=eval_rougeL_for_; R=4; BS=8; GA=4; EP=100; RUN=superni_order2_t5_$TAG ;;
  long3)
    ORDER=yelp,amazon,mnli,cb,copa,qqp,rte,imdb,sst2,dbpedia,agnews,yahoo,multirc,boolq,wic
    CFG=configs/gen_script_long_order3_t5_configs; METRIC=eval_exact_match_for_; R=8; BS=16; GA=2; EP=10; RUN=long_order3_t5_$TAG ;;
  long4)
    ORDER=mnli,cb,wic,copa,qqp,boolq,rte,imdb,yelp,amazon,sst2,dbpedia,agnews,multirc,yahoo
    CFG=configs/gen_script_long_order4_t5_configs; METRIC=eval_exact_match_for_; R=8; BS=16; GA=2; EP=10; RUN=long_order4_t5_$TAG ;;
  *) echo "unknown stream '$STREAM' (superni1 | superni2 | long3 | long4)"; exit 1 ;;
esac

export CUDA_DEVICE_ORDER="PCI_BUS_ID"
OUTROOT=logs_and_outputs/$RUN/outputs
IFS=',' read -ra TASKS <<< "$ORDER"
NTASKS=${NTASKS:-${#TASKS[@]}}          # NTASKS=3 runs only the first 3 tasks (quick checks)
if ! [[ $NTASKS =~ ^[0-9]+$ ]] || (( NTASKS < 1 || NTASKS > ${#TASKS[@]} )); then
  echo "NTASKS must be between 1 and ${#TASKS[@]}" >&2
  exit 2
fi
PREV=""
for (( i=0; i<NTASKS; i++ )); do
  T=${TASKS[$i]}
  OUT=$OUTROOT/$((i+1))-$T
  if [ "${EVAL_ONLY:-0}" = "1" ]; then MODE=(--do_predict); else MODE=(--do_train --do_predict); fi
  PREV_ARGS=()
  if [[ -n $PREV ]]; then PREV_ARGS=(--previous_lora_path "$PREV"); fi
  CUDA_VISIBLE_DEVICES="$GPU" python src/run_t5.py \
    "${MODE[@]}" \
    --predict_with_generate \
    --model_name_or_path "$MODEL" \
    --data_dir CL_Benchmark \
    --task_order "$ORDER" \
    --task_config_dir "$CFG/$T" \
    --output_dir "$OUT" \
    "${PREV_ARGS[@]}" \
    --per_device_train_batch_size $BS \
    --per_device_eval_batch_size 32 \
    --gradient_accumulation_steps $GA \
    --learning_rate 0.0003 \
    --num_train_epochs $EP \
    --run_name "$RUN" \
    --max_source_length 512 \
    --max_target_length 50 \
    --generation_max_length 50 \
    --add_task_name False \
    --add_dataset_name False \
    --overwrite_cache \
    --lr_scheduler_type constant \
    --warmup_steps 0 \
    --logging_strategy steps \
    --logging_steps 10 \
    --metric_for_best_model "${METRIC}$T" \
    --evaluation_strategy steps \
    --save_strategy steps \
    --save_total_limit 1 \
    --load_best_model_at_end \
    --lora_r $R \
    --lora_alpha 32 \
    --lora_dropout 0.0 \
    --data_replay_freq -1 \
    --model_name conifer \
    "${EXTRA[@]}"
  if [[ ${EVAL_ONLY:-0} != 1 ]]; then rm -rf -- "$OUT"/checkpoint-*; fi
  PREV=${PREV:+$PREV,}$OUT/saved_weights
done

python score_conifer.py "$RUN"
