#!/usr/bin/env python3
"""
Qwen3-8B 评估脚本
支持多种评估指标和任务
"""

import os
import json
import torch
import argparse
import numpy as np
from typing import List, Dict, Any, Optional
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import logging
from rouge import Rouge
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import jieba
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def setup_logging():
    """设置日志"""
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )


class QwenEvaluator:
    """Qwen评估器"""
    
    def __init__(self, 
                 base_model_path: str,
                 lora_model_path: Optional[str] = None,
                 device: str = "auto"):
        """
        初始化评估器
        
        Args:
            base_model_path: 基础模型路径
            lora_model_path: LoRA模型路径（如果有）
            device: 设备
        """
        self.base_model_path = base_model_path
        self.lora_model_path = lora_model_path
        self.device = device
        
        self.tokenizer = None
        self.model = None
        self.rouge = Rouge()
        
        self._load_model()
    
    def _load_model(self):
        """加载模型"""
        logger = logging.getLogger(__name__)
        logger.info(f"加载基础模型: {self.base_model_path}")
        
        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_path,
            trust_remote_code=True,
            padding_side="left",
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            device_map=self.device,
        )
        
        # 如果有LoRA模型，加载LoRA权重
        if self.lora_model_path:
            logger.info(f"加载LoRA模型: {self.lora_model_path}")
            self.model = PeftModel.from_pretrained(
                self.model,
                self.lora_model_path,
                torch_dtype=torch.float16,
            )
            self.model = self.model.merge_and_unload()
        
        self.model.eval()
        logger.info("模型加载完成")
    
    def generate_response(self, 
                         messages: List[Dict[str, str]],
                         max_new_tokens: int = 1024) -> str:
        """生成回复"""
        # 应用对话模板
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # 分词
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096
        )
        
        # 移动到设备
        if torch.cuda.is_available() and self.device != "cpu":
            inputs = {k: v.cuda() for k, v in inputs.items()}
        
        # 生成回复
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.8,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        
        # 解码回复
        response = self.tokenizer.decode(
            outputs[0][len(inputs["input_ids"][0]):],
            skip_special_tokens=True
        )
        
        return response.strip()
    
    def calculate_perplexity(self, texts: List[str]) -> float:
        """计算困惑度"""
        total_loss = 0
        total_tokens = 0
        
        for text in tqdm(texts, desc="计算困惑度"):
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=2048
            )
            
            if torch.cuda.is_available() and self.device != "cpu":
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
                num_tokens = inputs["input_ids"].size(1)
                
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens
        
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return perplexity
    
    def calculate_bleu(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """计算BLEU分数"""
        bleu_scores = []
        smoothing = SmoothingFunction().method1
        
        for pred, ref in zip(predictions, references):
            # 中文分词
            pred_tokens = list(jieba.cut(pred))
            ref_tokens = list(jieba.cut(ref))
            
            # 计算BLEU-4分数
            score = sentence_bleu(
                [ref_tokens], 
                pred_tokens,
                smoothing_function=smoothing
            )
            bleu_scores.append(score)
        
        return {
            "bleu_mean": np.mean(bleu_scores),
            "bleu_std": np.std(bleu_scores),
            "bleu_scores": bleu_scores
        }
    
    def calculate_rouge(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """计算ROUGE分数"""
        # 过滤空字符串
        valid_pairs = [(p, r) for p, r in zip(predictions, references) 
                      if p.strip() and r.strip()]
        
        if not valid_pairs:
            return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}
        
        predictions, references = zip(*valid_pairs)
        
        try:
            scores = self.rouge.get_scores(predictions, references, avg=True)
            return {
                "rouge-1": scores["rouge-1"]["f"],
                "rouge-2": scores["rouge-2"]["f"],
                "rouge-l": scores["rouge-l"]["f"]
            }
        except Exception as e:
            logging.warning(f"ROUGE计算失败: {e}")
            return {"rouge-1": 0.0, "rouge-2": 0.0, "rouge-l": 0.0}
    
    def evaluate_generation(self, 
                          test_data: List[Dict[str, Any]],
                          max_new_tokens: int = 1024) -> Dict[str, Any]:
        """评估生成任务"""
        logger = logging.getLogger(__name__)
        logger.info("开始评估生成任务...")
        
        predictions = []
        references = []
        
        for item in tqdm(test_data, desc="生成回复"):
            # 构建消息
            if "conversations" in item:
                # 取最后一个assistant回复作为参考
                conversations = item["conversations"]
                messages = conversations[:-1]  # 去掉最后一个回复
                reference = conversations[-1]["content"]
            elif "instruction" in item and "output" in item:
                messages = [{"role": "user", "content": item["instruction"]}]
                reference = item["output"]
            else:
                continue
            
            # 生成回复
            prediction = self.generate_response(messages, max_new_tokens)
            
            predictions.append(prediction)
            references.append(reference)
        
        # 计算指标
        logger.info("计算评估指标...")
        bleu_scores = self.calculate_bleu(predictions, references)
        rouge_scores = self.calculate_rouge(predictions, references)
        
        results = {
            "num_samples": len(predictions),
            "bleu": bleu_scores,
            "rouge": rouge_scores,
            "samples": [
                {
                    "prediction": pred,
                    "reference": ref,
                    "bleu": bleu_scores["bleu_scores"][i] if i < len(bleu_scores["bleu_scores"]) else 0.0
                }
                for i, (pred, ref) in enumerate(zip(predictions[:10], references[:10]))  # 只保存前10个样本
            ]
        }
        
        return results
    
    def evaluate_classification(self, test_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """评估分类任务"""
        logger = logging.getLogger(__name__)
        logger.info("开始评估分类任务...")
        
        predictions = []
        true_labels = []
        
        for item in tqdm(test_data, desc="分类预测"):
            # 构建提示
            if "text" in item and "label" in item:
                prompt = f"请对以下文本进行分类：\n{item['text']}\n分类结果："
                messages = [{"role": "user", "content": prompt}]
                true_label = item["label"]
            else:
                continue
            
            # 生成预测
            prediction = self.generate_response(messages, max_new_tokens=50)
            
            predictions.append(prediction.strip())
            true_labels.append(str(true_label))
        
        # 计算准确率（简单匹配）
        correct = sum(1 for pred, true in zip(predictions, true_labels) 
                     if pred.lower() == true.lower())
        accuracy = correct / len(predictions) if predictions else 0.0
        
        results = {
            "num_samples": len(predictions),
            "accuracy": accuracy,
            "samples": [
                {
                    "prediction": pred,
                    "true_label": true,
                    "correct": pred.lower() == true.lower()
                }
                for pred, true in zip(predictions[:10], true_labels[:10])
            ]
        }
        
        return results
    
    def evaluate_perplexity(self, test_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """评估困惑度"""
        logger = logging.getLogger(__name__)
        logger.info("开始评估困惑度...")
        
        texts = []
        for item in test_data:
            if "text" in item:
                texts.append(item["text"])
            elif "conversations" in item:
                # 将对话转换为文本
                text = self.tokenizer.apply_chat_template(
                    item["conversations"],
                    tokenize=False,
                    add_generation_prompt=False
                )
                texts.append(text)
        
        perplexity = self.calculate_perplexity(texts)
        
        return {
            "num_samples": len(texts),
            "perplexity": perplexity
        }


def load_test_data(data_path: str) -> List[Dict[str, Any]]:
    """加载测试数据"""
    if data_path.endswith('.json'):
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    elif data_path.endswith('.jsonl'):
        data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    else:
        # 尝试作为HuggingFace数据集加载
        dataset = load_dataset(data_path, split='test')
        data = list(dataset)
    
    return data


def main():
    parser = argparse.ArgumentParser(description="Qwen3-8B 评估脚本")
    parser.add_argument("--base_model", type=str, required=True, help="基础模型路径")
    parser.add_argument("--lora_model", type=str, help="LoRA模型路径")
    parser.add_argument("--test_data", type=str, required=True, help="测试数据路径")
    parser.add_argument("--task_type", type=str, default="generation",
                       choices=["generation", "classification", "perplexity"],
                       help="评估任务类型")
    parser.add_argument("--output_file", type=str, help="评估结果输出文件")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="最大新token数")
    parser.add_argument("--device", type=str, default="auto", help="设备")
    parser.add_argument("--max_samples", type=int, help="最大样本数（用于测试）")
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # 创建评估器
    evaluator = QwenEvaluator(
        base_model_path=args.base_model,
        lora_model_path=args.lora_model,
        device=args.device
    )
    
    # 加载测试数据
    logger.info(f"加载测试数据: {args.test_data}")
    test_data = load_test_data(args.test_data)
    
    if args.max_samples:
        test_data = test_data[:args.max_samples]
    
    logger.info(f"测试样本数: {len(test_data)}")
    
    # 执行评估
    if args.task_type == "generation":
        results = evaluator.evaluate_generation(test_data, args.max_new_tokens)
    elif args.task_type == "classification":
        results = evaluator.evaluate_classification(test_data)
    elif args.task_type == "perplexity":
        results = evaluator.evaluate_perplexity(test_data)
    else:
        raise ValueError(f"不支持的任务类型: {args.task_type}")
    
    # 输出结果
    logger.info("评估完成！")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    
    # 保存结果
    if args.output_file:
        with open(args.output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info(f"评估结果已保存到: {args.output_file}")


if __name__ == "__main__":
    main()