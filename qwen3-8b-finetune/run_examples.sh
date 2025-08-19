#!/bin/bash

# Qwen3-8B 微调示例脚本
# 使用前请确保已安装所有依赖: pip install -r requirements.txt

echo "=== Qwen3-8B 微调工具包示例 ==="

# 1. 数据处理示例
echo "1. 数据处理示例..."
python scripts/data_processor.py \
  --input data/sample_data.json \
  --output data/processed_data.json \
  --input_format qwen \
  --split \
  --validate

# 2. LoRA微调示例
echo "2. LoRA微调示例..."
python scripts/train.py --config configs/lora_config.json

# 3. 推理示例
echo "3. 推理示例..."
python scripts/inference.py \
  --base_model Qwen/Qwen2.5-8B-Instruct \
  --lora_model ./models/qwen3-8b-lora \
  --mode generate \
  --prompt "请介绍一下人工智能的发展历史"

# 4. 评估示例
echo "4. 评估示例..."
python scripts/evaluate.py \
  --base_model Qwen/Qwen2.5-8B-Instruct \
  --lora_model ./models/qwen3-8b-lora \
  --test_data data/processed_data_test.json \
  --task_type generation \
  --output_file eval_results.json \
  --max_samples 10

echo "=== 示例运行完成 ==="