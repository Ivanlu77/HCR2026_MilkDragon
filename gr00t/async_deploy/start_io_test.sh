python async_deploy/process_dataset.py \
  --dataset /workspace/datasets/Lerobot_1028_12_dim \
  --endpoint tcp://127.0.0.1:5560 \
  --video-keys oak_front,wrist \
  --video-delta-indices 0 \
  --video-frequency-hz 30 \
  --operating-frequency-hz 5 \
  --image-height 224 --image-width 224 \
  --video-backend torchvision_av \
  --overwrite \
  > "async_deploy/processor.log" 2>&1