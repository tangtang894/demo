#!/usr/bin/env python3
"""
Qwen3-8B 推理脚本
支持LoRA和QLoRA微调后的模型推理
"""

import torch
import argparse
import json
from typing import List, Dict, Any, Optional
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    GenerationConfig,
)
from peft import PeftModel
import logging


def setup_logging():
    """设置日志"""
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )


class QwenInferenceEngine:
    """Qwen推理引擎"""
    
    def __init__(self, 
                 base_model_path: str,
                 lora_model_path: Optional[str] = None,
                 use_qlora: bool = False,
                 device: str = "auto"):
        """
        初始化推理引擎
        
        Args:
            base_model_path: 基础模型路径
            lora_model_path: LoRA模型路径（如果有）
            use_qlora: 是否使用QLoRA
            device: 设备
        """
        self.base_model_path = base_model_path
        self.lora_model_path = lora_model_path
        self.use_qlora = use_qlora
        self.device = device
        
        self.tokenizer = None
        self.model = None
        self.generation_config = None
        
        self._load_model()
        self._setup_generation_config()
    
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
        
        # 设置特殊token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 配置量化
        quantization_config = None
        if self.use_qlora:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        
        # 加载基础模型
        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            quantization_config=quantization_config,
            torch_dtype=torch.float16 if not self.use_qlora else None,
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
    
    def _setup_generation_config(self):
        """设置生成配置"""
        self.generation_config = GenerationConfig(
            temperature=0.7,
            top_p=0.8,
            top_k=50,
            repetition_penalty=1.1,
            max_new_tokens=2048,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
    
    def chat(self, 
             messages: List[Dict[str, str]], 
             temperature: float = 0.7,
             top_p: float = 0.8,
             max_new_tokens: int = 2048) -> str:
        """
        对话生成
        
        Args:
            messages: 对话消息列表
            temperature: 温度参数
            top_p: top_p参数
            max_new_tokens: 最大新token数
            
        Returns:
            生成的回复
        """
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
        
        # 更新生成配置
        generation_config = GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        
        # 生成回复
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config,
                use_cache=True,
            )
        
        # 解码回复
        response = self.tokenizer.decode(
            outputs[0][len(inputs["input_ids"][0]):],
            skip_special_tokens=True
        )
        
        return response.strip()
    
    def generate(self, 
                 prompt: str,
                 temperature: float = 0.7,
                 top_p: float = 0.8,
                 max_new_tokens: int = 2048) -> str:
        """
        文本生成
        
        Args:
            prompt: 输入提示
            temperature: 温度参数
            top_p: top_p参数
            max_new_tokens: 最大新token数
            
        Returns:
            生成的文本
        """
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
        
        # 更新生成配置
        generation_config = GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        
        # 生成文本
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=generation_config,
                use_cache=True,
            )
        
        # 解码文本
        generated_text = self.tokenizer.decode(
            outputs[0][len(inputs["input_ids"][0]):],
            skip_special_tokens=True
        )
        
        return generated_text.strip()
    
    def batch_generate(self, 
                      prompts: List[str],
                      temperature: float = 0.7,
                      top_p: float = 0.8,
                      max_new_tokens: int = 2048) -> List[str]:
        """
        批量生成
        
        Args:
            prompts: 输入提示列表
            temperature: 温度参数
            top_p: top_p参数
            max_new_tokens: 最大新token数
            
        Returns:
            生成的文本列表
        """
        results = []
        for prompt in prompts:
            result = self.generate(prompt, temperature, top_p, max_new_tokens)
            results.append(result)
        return results


def interactive_chat(engine: QwenInferenceEngine):
    """交互式对话"""
    print("=== Qwen3-8B 交互式对话 ===")
    print("输入 'quit' 或 'exit' 退出")
    print("输入 'clear' 清空对话历史")
    print("-" * 50)
    
    messages = []
    
    while True:
        try:
            user_input = input("\n用户: ").strip()
            
            if user_input.lower() in ['quit', 'exit']:
                print("再见！")
                break
            
            if user_input.lower() == 'clear':
                messages = []
                print("对话历史已清空")
                continue
            
            if not user_input:
                continue
            
            # 添加用户消息
            messages.append({"role": "user", "content": user_input})
            
            # 生成回复
            print("助手: ", end="", flush=True)
            response = engine.chat(messages)
            print(response)
            
            # 添加助手回复
            messages.append({"role": "assistant", "content": response})
            
        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}")


def main():
    parser = argparse.ArgumentParser(description="Qwen3-8B 推理脚本")
    parser.add_argument("--base_model", type=str, required=True, help="基础模型路径")
    parser.add_argument("--lora_model", type=str, help="LoRA模型路径")
    parser.add_argument("--use_qlora", action="store_true", help="使用QLoRA")
    parser.add_argument("--device", type=str, default="auto", help="设备")
    parser.add_argument("--mode", type=str, default="chat", 
                       choices=["chat", "generate", "batch"],
                       help="运行模式")
    parser.add_argument("--prompt", type=str, help="输入提示（generate模式）")
    parser.add_argument("--prompts_file", type=str, help="批量提示文件（batch模式）")
    parser.add_argument("--output_file", type=str, help="输出文件（batch模式）")
    parser.add_argument("--temperature", type=float, default=0.7, help="温度参数")
    parser.add_argument("--top_p", type=float, default=0.8, help="top_p参数")
    parser.add_argument("--max_new_tokens", type=int, default=2048, help="最大新token数")
    
    args = parser.parse_args()
    
    # 设置日志
    setup_logging()
    
    # 创建推理引擎
    engine = QwenInferenceEngine(
        base_model_path=args.base_model,
        lora_model_path=args.lora_model,
        use_qlora=args.use_qlora,
        device=args.device
    )
    
    if args.mode == "chat":
        # 交互式对话
        interactive_chat(engine)
    
    elif args.mode == "generate":
        # 单次生成
        if not args.prompt:
            print("错误: generate模式需要提供--prompt参数")
            return
        
        response = engine.generate(
            args.prompt,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens
        )
        
        print("输入:")
        print(args.prompt)
        print("\n输出:")
        print(response)
    
    elif args.mode == "batch":
        # 批量生成
        if not args.prompts_file:
            print("错误: batch模式需要提供--prompts_file参数")
            return
        
        # 加载提示
        with open(args.prompts_file, 'r', encoding='utf-8') as f:
            if args.prompts_file.endswith('.json'):
                prompts = json.load(f)
            else:
                prompts = [line.strip() for line in f if line.strip()]
        
        # 批量生成
        responses = engine.batch_generate(
            prompts,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens
        )
        
        # 保存结果
        results = []
        for prompt, response in zip(prompts, responses):
            results.append({
                "prompt": prompt,
                "response": response
            })
        
        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"结果已保存到: {args.output_file}")
        else:
            for result in results:
                print(f"输入: {result['prompt']}")
                print(f"输出: {result['response']}")
                print("-" * 50)


if __name__ == "__main__":
    main()