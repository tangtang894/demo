#!/usr/bin/env python3
"""
Qwen3-8B 微调训练脚本
支持 LoRA 和 QLoRA 微调方法
"""

import os
import json
import torch
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from datasets import load_dataset, Dataset
import argparse


@dataclass
class ModelArguments:
    """模型相关参数"""
    model_name_or_path: str = field(
        default="Qwen/Qwen2.5-8B-Instruct",
        metadata={"help": "模型路径或名称"}
    )
    use_lora: bool = field(
        default=True,
        metadata={"help": "是否使用LoRA微调"}
    )
    use_qlora: bool = field(
        default=False,
        metadata={"help": "是否使用QLoRA微调（4bit量化）"}
    )
    lora_rank: int = field(
        default=64,
        metadata={"help": "LoRA rank"}
    )
    lora_alpha: int = field(
        default=16,
        metadata={"help": "LoRA alpha"}
    )
    lora_dropout: float = field(
        default=0.1,
        metadata={"help": "LoRA dropout"}
    )
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        metadata={"help": "LoRA目标模块"}
    )


@dataclass
class DataArguments:
    """数据相关参数"""
    data_path: str = field(
        default="data/train.json",
        metadata={"help": "训练数据路径"}
    )
    eval_data_path: Optional[str] = field(
        default=None,
        metadata={"help": "评估数据路径"}
    )
    max_seq_length: int = field(
        default=2048,
        metadata={"help": "最大序列长度"}
    )
    template_name: str = field(
        default="qwen",
        metadata={"help": "对话模板名称"}
    )


def setup_logging():
    """设置日志"""
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )


def load_tokenizer_and_model(model_args: ModelArguments):
    """加载分词器和模型"""
    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True,
        padding_side="right",
    )
    
    # 设置特殊token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 配置量化
    quantization_config = None
    if model_args.use_qlora:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        quantization_config=quantization_config,
        torch_dtype=torch.float16 if not model_args.use_qlora else None,
        trust_remote_code=True,
        device_map="auto",
    )
    
    # 准备模型用于训练
    if model_args.use_qlora:
        model = prepare_model_for_kbit_training(model)
    
    # 配置LoRA
    if model_args.use_lora or model_args.use_qlora:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=model_args.lora_rank,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            target_modules=model_args.target_modules,
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    
    return tokenizer, model


def format_conversation(example: Dict[str, Any], tokenizer) -> Dict[str, Any]:
    """格式化对话数据"""
    # 支持多种数据格式
    if "conversations" in example:
        # 多轮对话格式
        messages = example["conversations"]
    elif "instruction" in example and "output" in example:
        # 指令-输出格式
        messages = [
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["output"]}
        ]
    elif "input" in example and "output" in example:
        # 输入-输出格式
        messages = [
            {"role": "user", "content": example["input"]},
            {"role": "assistant", "content": example["output"]}
        ]
    else:
        raise ValueError("不支持的数据格式")
    
    # 使用Qwen的对话模板
    formatted_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    
    return {"text": formatted_text}


def preprocess_dataset(dataset: Dataset, tokenizer, data_args: DataArguments):
    """预处理数据集"""
    # 格式化对话
    dataset = dataset.map(
        lambda x: format_conversation(x, tokenizer),
        remove_columns=dataset.column_names
    )
    
    # 分词
    def tokenize_function(examples):
        # 分词
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            padding=False,
            max_length=data_args.max_seq_length,
            return_overflowing_tokens=False,
        )
        
        # 设置labels
        tokenized["labels"] = tokenized["input_ids"].copy()
        
        return tokenized
    
    dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset",
    )
    
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Qwen3-8B 微调训练")
    parser.add_argument("--config", type=str, help="配置文件路径")
    args = parser.parse_args()
    
    # 设置日志
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # 解析参数
    model_args = ModelArguments()
    data_args = DataArguments()
    
    # 如果提供了配置文件，加载配置
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # 更新参数
        for key, value in config.get("model", {}).items():
            if hasattr(model_args, key):
                setattr(model_args, key, value)
        
        for key, value in config.get("data", {}).items():
            if hasattr(data_args, key):
                setattr(data_args, key, value)
    
    logger.info(f"模型参数: {model_args}")
    logger.info(f"数据参数: {data_args}")
    
    # 加载分词器和模型
    logger.info("加载分词器和模型...")
    tokenizer, model = load_tokenizer_and_model(model_args)
    
    # 加载数据集
    logger.info("加载数据集...")
    if data_args.data_path.endswith('.json'):
        train_dataset = load_dataset('json', data_files=data_args.data_path, split='train')
    else:
        train_dataset = load_dataset(data_args.data_path, split='train')
    
    eval_dataset = None
    if data_args.eval_data_path:
        if data_args.eval_data_path.endswith('.json'):
            eval_dataset = load_dataset('json', data_files=data_args.eval_data_path, split='train')
        else:
            eval_dataset = load_dataset(data_args.eval_data_path, split='train')
    
    # 预处理数据
    logger.info("预处理数据...")
    train_dataset = preprocess_dataset(train_dataset, tokenizer, data_args)
    if eval_dataset:
        eval_dataset = preprocess_dataset(eval_dataset, tokenizer, data_args)
    
    logger.info(f"训练集大小: {len(train_dataset)}")
    if eval_dataset:
        logger.info(f"评估集大小: {len(eval_dataset)}")
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir="./models/qwen3-8b-finetuned",
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        warmup_steps=100,
        max_steps=-1,
        learning_rate=5e-5,
        fp16=True,
        logging_steps=10,
        logging_dir="./logs",
        evaluation_strategy="steps" if eval_dataset else "no",
        eval_steps=500 if eval_dataset else None,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True if eval_dataset else False,
        ddp_find_unused_parameters=False,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        report_to=None,
    )
    
    # 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # 开始训练
    logger.info("开始训练...")
    trainer.train()
    
    # 保存模型
    logger.info("保存模型...")
    trainer.save_model()
    tokenizer.save_pretrained(training_args.output_dir)
    
    # 如果使用LoRA，保存LoRA权重
    if model_args.use_lora or model_args.use_qlora:
        model.save_pretrained(training_args.output_dir)
    
    logger.info("训练完成！")


if __name__ == "__main__":
    main()