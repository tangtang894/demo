# Qwen3-8B 微调工具包

这是一个完整的Qwen3-8B模型微调工具包，支持LoRA、QLoRA和全参数微调，提供了从数据处理到模型评估的完整流程。

## 🚀 特性

- ✅ 支持多种微调方法：LoRA、QLoRA、全参数微调
- ✅ 完整的数据处理流程，支持多种数据格式
- ✅ 灵活的配置系统，支持JSON配置文件
- ✅ 内置推理引擎，支持交互式对话
- ✅ 全面的评估指标：BLEU、ROUGE、困惑度等
- ✅ 支持DeepSpeed加速训练
- ✅ 详细的日志和监控

## 📁 项目结构

```
qwen3-8b-finetune/
├── configs/                    # 配置文件
│   ├── lora_config.json       # LoRA微调配置
│   ├── qlora_config.json      # QLoRA微调配置
│   ├── full_finetune_config.json # 全参数微调配置
│   └── deepspeed_config.json  # DeepSpeed配置
├── scripts/                    # 脚本文件
│   ├── train.py               # 训练脚本
│   ├── inference.py           # 推理脚本
│   ├── evaluate.py            # 评估脚本
│   └── data_processor.py      # 数据处理脚本
├── data/                      # 数据目录
│   └── sample_data.json       # 示例数据
├── models/                    # 模型保存目录
├── logs/                      # 日志目录
├── requirements.txt           # 依赖文件
└── README.md                  # 说明文档
```

## 🔧 环境配置

### 1. 克隆项目
```bash
git clone <your-repo-url>
cd qwen3-8b-finetune
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 系统要求
- Python 3.8+
- CUDA 11.8+ (推荐)
- GPU内存: 至少24GB (LoRA/QLoRA), 80GB+ (全参数微调)
- 系统内存: 32GB+

## 📊 数据准备

### 支持的数据格式

1. **Qwen格式** (推荐)
```json
[
  {
    "conversations": [
      {"role": "user", "content": "你好"},
      {"role": "assistant", "content": "你好！有什么可以帮助你的吗？"}
    ]
  }
]
```

2. **Alpaca格式**
```json
[
  {
    "instruction": "请介绍一下人工智能",
    "input": "",
    "output": "人工智能是..."
  }
]
```

3. **简单格式**
```json
[
  {
    "input": "什么是机器学习？",
    "output": "机器学习是..."
  }
]
```

### 数据处理

使用数据处理脚本转换和验证数据：

```bash
# 转换数据格式
python scripts/data_processor.py \
  --input data/raw_data.json \
  --output data/processed_data.json \
  --input_format alpaca \
  --split \
  --validate

# 参数说明：
# --input: 输入数据文件路径
# --output: 输出数据文件路径  
# --input_format: 输入数据格式 (alpaca/sharegpt/simple/qwen)
# --split: 是否分割数据集
# --validate: 是否验证数据格式
```

## 🏋️ 模型训练

### 1. LoRA微调 (推荐)

```bash
python scripts/train.py --config configs/lora_config.json
```

**特点：**
- 内存需求低 (24GB GPU即可)
- 训练速度快
- 效果好，适合大多数场景

### 2. QLoRA微调

```bash  
python scripts/train.py --config configs/qlora_config.json
```

**特点：**
- 内存需求最低 (16GB GPU即可)
- 使用4bit量化
- 适合资源受限环境

### 3. 全参数微调

```bash
# 单GPU
python scripts/train.py --config configs/full_finetune_config.json

# 多GPU (使用DeepSpeed)
deepspeed scripts/train.py --config configs/full_finetune_config.json
```

**特点：**
- 效果最好
- 内存需求大 (80GB+ GPU)
- 适合有充足资源的场景

### 自定义训练参数

你可以直接传递参数而不使用配置文件：

```bash
python scripts/train.py \
  --model_name_or_path Qwen/Qwen2.5-8B-Instruct \
  --data_path data/train.json \
  --eval_data_path data/eval.json \
  --use_lora \
  --lora_rank 64 \
  --output_dir ./models/my-qwen-model \
  --num_train_epochs 3 \
  --per_device_train_batch_size 1 \
  --learning_rate 5e-5
```

## 🔍 模型推理

### 1. 交互式对话

```bash
python scripts/inference.py \
  --base_model Qwen/Qwen2.5-8B-Instruct \
  --lora_model ./models/qwen3-8b-lora \
  --mode chat
```

### 2. 单次生成

```bash
python scripts/inference.py \
  --base_model Qwen/Qwen2.5-8B-Instruct \
  --lora_model ./models/qwen3-8b-lora \
  --mode generate \
  --prompt "请介绍一下深度学习"
```

### 3. 批量推理

```bash
python scripts/inference.py \
  --base_model Qwen/Qwen2.5-8B-Instruct \
  --lora_model ./models/qwen3-8b-lora \
  --mode batch \
  --prompts_file prompts.txt \
  --output_file results.json
```

## 📈 模型评估

### 1. 生成任务评估

```bash
python scripts/evaluate.py \
  --base_model Qwen/Qwen2.5-8B-Instruct \
  --lora_model ./models/qwen3-8b-lora \
  --test_data data/test.json \
  --task_type generation \
  --output_file eval_results.json
```

### 2. 分类任务评估

```bash
python scripts/evaluate.py \
  --base_model Qwen/Qwen2.5-8B-Instruct \
  --lora_model ./models/qwen3-8b-lora \
  --test_data data/test_classification.json \
  --task_type classification
```

### 3. 困惑度评估

```bash
python scripts/evaluate.py \
  --base_model Qwen/Qwen2.5-8B-Instruct \
  --lora_model ./models/qwen3-8b-lora \
  --test_data data/test.json \
  --task_type perplexity
```

## ⚙️ 配置说明

### 模型配置

```json
{
  "model": {
    "model_name_or_path": "Qwen/Qwen2.5-8B-Instruct",  // 基础模型路径
    "use_lora": true,                                    // 是否使用LoRA
    "use_qlora": false,                                  // 是否使用QLoRA
    "lora_rank": 64,                                     // LoRA rank
    "lora_alpha": 16,                                    // LoRA alpha
    "lora_dropout": 0.1,                                 // LoRA dropout
    "target_modules": ["q_proj", "k_proj", "v_proj"]    // LoRA目标模块
  }
}
```

### 训练配置

```json
{
  "training": {
    "output_dir": "./models/qwen3-8b-lora",    // 输出目录
    "num_train_epochs": 3,                      // 训练轮数
    "per_device_train_batch_size": 1,          // 每设备批次大小
    "gradient_accumulation_steps": 8,          // 梯度累积步数
    "learning_rate": 5e-5,                     // 学习率
    "warmup_steps": 100,                       // 预热步数
    "logging_steps": 10,                       // 日志记录间隔
    "save_steps": 500,                         // 模型保存间隔
    "evaluation_strategy": "steps",            // 评估策略
    "eval_steps": 500                          // 评估间隔
  }
}
```

## 🎯 最佳实践

### 1. 数据质量
- 确保数据格式正确，使用 `data_processor.py` 验证
- 数据量建议: 1000+ 样本用于LoRA，10000+ 样本用于全参数微调
- 保持数据的多样性和质量

### 2. 超参数调优
- **学习率**: LoRA (5e-5), QLoRA (2e-4), 全参数 (1e-5)
- **LoRA rank**: 通常在 8-128 之间，64 是个好的起点
- **批次大小**: 根据GPU内存调整，使用梯度累积增加有效批次大小

### 3. 训练监控
- 使用 TensorBoard 监控训练过程：`tensorboard --logdir ./logs`
- 关注训练损失和验证损失的变化
- 设置合适的保存和评估间隔

### 4. 内存优化
- 使用 `gradient_checkpointing=True` 减少内存使用
- 对于大模型，考虑使用 DeepSpeed ZeRO
- QLoRA 可以显著减少内存需求

## 🐛 常见问题

### Q1: CUDA内存不足
**A1:** 
- 减少 `per_device_train_batch_size`
- 增加 `gradient_accumulation_steps` 保持有效批次大小
- 使用 `gradient_checkpointing=True`
- 考虑使用QLoRA或DeepSpeed

### Q2: 训练速度慢
**A2:**
- 使用多GPU训练
- 启用 `fp16=True` 或 `bf16=True`
- 使用更大的批次大小
- 考虑使用Flash Attention

### Q3: 模型效果不好
**A3:**
- 检查数据质量和格式
- 调整学习率和训练轮数
- 增加训练数据量
- 尝试不同的LoRA配置

### Q4: 推理速度慢
**A4:**
- 使用 `torch.compile()` (PyTorch 2.0+)
- 考虑模型量化 (int8/int4)
- 使用vLLM等推理框架
- 批量推理而非单条推理

## 📚 参考资料

- [Qwen2.5 官方文档](https://github.com/QwenLM/Qwen2.5)
- [LoRA 论文](https://arxiv.org/abs/2106.09685)
- [QLoRA 论文](https://arxiv.org/abs/2305.14314)
- [Transformers 文档](https://huggingface.co/docs/transformers)
- [PEFT 文档](https://huggingface.co/docs/peft)

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

---

如果这个工具包对你有帮助，请给个 ⭐ Star！