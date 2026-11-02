# train_hand.sh
BASE_MODEL=/home/user/yifei.chen/data/models/GR00T-N1.5-3B

DATASET=lerobot_0709
MODEL_NAME=turning_weighted
STEPS=40000

DEFAULT_DATA_PATH="/home/user/wenjie.mei/dataset/modality_ver_22/${DATASET}"
DEFAULT_CKPT_PATH="/home/user/wenjie.mei/train_model_results/0.0.6/${DATASET}/${MODEL_NAME}"

DATA_PATH=${1:-$DEFAULT_DATA_PATH}
OUTPUT_DIR=${2:-$DEFAULT_CKPT_PATH}
PYTHONPATH=$PWD python -W "ignore::UserWarning:torchvision.io._video_deprecation_warning" scripts/gr00t_finetune.py \
        --base_model_path $BASE_MODEL \
        --dataset-path $DATA_PATH \
        --data_config unified_data_config \
        --num-gpus 1 \
        --batch-size 16 \
        --dataloader_num_workers 12 \
        --embodiment-tag new_embodiment \
        --output-dir $OUTPUT_DIR \
        --video_backend  torchvision_av \
        --report_to tensorboard \
        --max-steps ${STEPS} \
        --lr_scheduler warmup_multistep \
        --save_steps 10000 \
        --multi_step 5000 10000 15000 20000 30000 \
        --decay 0.5 0.5 0.5 0.2 0.5 \
        --use_step_weighted_loss \
         > TR_D_${DATASET}_M_${MODEL_NAME}_S_${STEPS}.log 2>&1 &