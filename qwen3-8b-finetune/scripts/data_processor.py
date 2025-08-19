#!/usr/bin/env python3
"""
数据处理脚本
用于处理和转换各种格式的训练数据
"""

import json
import os
import argparse
from typing import List, Dict, Any
from datasets import load_dataset, Dataset
import pandas as pd


class DataProcessor:
    """数据处理器"""
    
    def __init__(self):
        self.supported_formats = ['json', 'jsonl', 'csv', 'xlsx', 'alpaca', 'sharegpt']
    
    def load_data(self, file_path: str, format_type: str = 'auto') -> List[Dict[str, Any]]:
        """加载数据"""
        if format_type == 'auto':
            format_type = self._detect_format(file_path)
        
        if format_type == 'json':
            return self._load_json(file_path)
        elif format_type == 'jsonl':
            return self._load_jsonl(file_path)
        elif format_type == 'csv':
            return self._load_csv(file_path)
        elif format_type == 'xlsx':
            return self._load_xlsx(file_path)
        else:
            raise ValueError(f"不支持的格式: {format_type}")
    
    def _detect_format(self, file_path: str) -> str:
        """自动检测文件格式"""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.json':
            return 'json'
        elif ext == '.jsonl':
            return 'jsonl'
        elif ext == '.csv':
            return 'csv'
        elif ext in ['.xlsx', '.xls']:
            return 'xlsx'
        else:
            raise ValueError(f"无法识别的文件扩展名: {ext}")
    
    def _load_json(self, file_path: str) -> List[Dict[str, Any]]:
        """加载JSON文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, list) else [data]
    
    def _load_jsonl(self, file_path: str) -> List[Dict[str, Any]]:
        """加载JSONL文件"""
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data
    
    def _load_csv(self, file_path: str) -> List[Dict[str, Any]]:
        """加载CSV文件"""
        df = pd.read_csv(file_path)
        return df.to_dict('records')
    
    def _load_xlsx(self, file_path: str) -> List[Dict[str, Any]]:
        """加载Excel文件"""
        df = pd.read_excel(file_path)
        return df.to_dict('records')
    
    def convert_to_qwen_format(self, data: List[Dict[str, Any]], 
                              input_format: str = 'auto') -> List[Dict[str, Any]]:
        """转换为Qwen对话格式"""
        if input_format == 'auto':
            input_format = self._detect_input_format(data[0] if data else {})
        
        converted_data = []
        
        for item in data:
            if input_format == 'alpaca':
                converted_item = self._convert_alpaca_format(item)
            elif input_format == 'sharegpt':
                converted_item = self._convert_sharegpt_format(item)
            elif input_format == 'simple':
                converted_item = self._convert_simple_format(item)
            elif input_format == 'qwen':
                converted_item = item  # 已经是Qwen格式
            else:
                raise ValueError(f"不支持的输入格式: {input_format}")
            
            if converted_item:
                converted_data.append(converted_item)
        
        return converted_data
    
    def _detect_input_format(self, sample: Dict[str, Any]) -> str:
        """检测输入数据格式"""
        if 'conversations' in sample:
            return 'qwen'
        elif 'instruction' in sample and 'output' in sample:
            return 'alpaca'
        elif 'conversations' in sample and isinstance(sample['conversations'], list):
            return 'sharegpt'
        elif 'input' in sample and 'output' in sample:
            return 'simple'
        else:
            return 'unknown'
    
    def _convert_alpaca_format(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """转换Alpaca格式"""
        instruction = item.get('instruction', '')
        input_text = item.get('input', '')
        output_text = item.get('output', '')
        
        if not output_text:
            return None
        
        # 构建用户消息
        user_content = instruction
        if input_text:
            user_content += f"\n\n{input_text}"
        
        conversations = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": output_text}
        ]
        
        return {"conversations": conversations}
    
    def _convert_sharegpt_format(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """转换ShareGPT格式"""
        conversations = []
        
        for conv in item.get('conversations', []):
            role = conv.get('from', '')
            content = conv.get('value', '')
            
            # 映射角色
            if role in ['human', 'user']:
                role = 'user'
            elif role in ['gpt', 'assistant', 'bot']:
                role = 'assistant'
            elif role == 'system':
                role = 'system'
            else:
                continue
            
            conversations.append({"role": role, "content": content})
        
        return {"conversations": conversations} if conversations else None
    
    def _convert_simple_format(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """转换简单输入-输出格式"""
        input_text = item.get('input', '')
        output_text = item.get('output', '')
        
        if not input_text or not output_text:
            return None
        
        conversations = [
            {"role": "user", "content": input_text},
            {"role": "assistant", "content": output_text}
        ]
        
        return {"conversations": conversations}
    
    def save_data(self, data: List[Dict[str, Any]], output_path: str):
        """保存数据"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def split_data(self, data: List[Dict[str, Any]], 
                   train_ratio: float = 0.8, 
                   eval_ratio: float = 0.1,
                   test_ratio: float = 0.1) -> tuple:
        """分割数据集"""
        total = len(data)
        train_size = int(total * train_ratio)
        eval_size = int(total * eval_ratio)
        
        train_data = data[:train_size]
        eval_data = data[train_size:train_size + eval_size]
        test_data = data[train_size + eval_size:]
        
        return train_data, eval_data, test_data
    
    def validate_data(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """验证数据格式"""
        stats = {
            'total_samples': len(data),
            'valid_samples': 0,
            'invalid_samples': 0,
            'errors': []
        }
        
        for i, item in enumerate(data):
            try:
                if 'conversations' not in item:
                    stats['errors'].append(f"样本 {i}: 缺少 'conversations' 字段")
                    stats['invalid_samples'] += 1
                    continue
                
                conversations = item['conversations']
                if not isinstance(conversations, list):
                    stats['errors'].append(f"样本 {i}: 'conversations' 不是列表")
                    stats['invalid_samples'] += 1
                    continue
                
                if len(conversations) == 0:
                    stats['errors'].append(f"样本 {i}: 'conversations' 为空")
                    stats['invalid_samples'] += 1
                    continue
                
                for j, conv in enumerate(conversations):
                    if 'role' not in conv or 'content' not in conv:
                        stats['errors'].append(f"样本 {i}, 对话 {j}: 缺少 'role' 或 'content' 字段")
                        stats['invalid_samples'] += 1
                        break
                else:
                    stats['valid_samples'] += 1
                    
            except Exception as e:
                stats['errors'].append(f"样本 {i}: {str(e)}")
                stats['invalid_samples'] += 1
        
        return stats


def main():
    parser = argparse.ArgumentParser(description="数据处理脚本")
    parser.add_argument("--input", type=str, required=True, help="输入数据文件路径")
    parser.add_argument("--output", type=str, required=True, help="输出数据文件路径")
    parser.add_argument("--format", type=str, default="auto", 
                       choices=['auto', 'json', 'jsonl', 'csv', 'xlsx'],
                       help="输入文件格式")
    parser.add_argument("--input_format", type=str, default="auto",
                       choices=['auto', 'alpaca', 'sharegpt', 'simple', 'qwen'],
                       help="输入数据格式")
    parser.add_argument("--split", action="store_true", help="是否分割数据集")
    parser.add_argument("--train_ratio", type=float, default=0.8, help="训练集比例")
    parser.add_argument("--eval_ratio", type=float, default=0.1, help="验证集比例")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="测试集比例")
    parser.add_argument("--validate", action="store_true", help="验证数据格式")
    
    args = parser.parse_args()
    
    processor = DataProcessor()
    
    # 加载数据
    print(f"加载数据: {args.input}")
    data = processor.load_data(args.input, args.format)
    print(f"加载了 {len(data)} 条数据")
    
    # 转换格式
    print("转换数据格式...")
    converted_data = processor.convert_to_qwen_format(data, args.input_format)
    print(f"转换后有 {len(converted_data)} 条有效数据")
    
    # 验证数据
    if args.validate:
        print("验证数据格式...")
        stats = processor.validate_data(converted_data)
        print(f"验证结果: {stats}")
    
    # 分割数据集
    if args.split:
        print("分割数据集...")
        train_data, eval_data, test_data = processor.split_data(
            converted_data, args.train_ratio, args.eval_ratio, args.test_ratio
        )
        
        # 保存分割后的数据
        output_dir = os.path.dirname(args.output)
        output_name = os.path.splitext(os.path.basename(args.output))[0]
        
        train_path = os.path.join(output_dir, f"{output_name}_train.json")
        eval_path = os.path.join(output_dir, f"{output_name}_eval.json")
        test_path = os.path.join(output_dir, f"{output_name}_test.json")
        
        processor.save_data(train_data, train_path)
        processor.save_data(eval_data, eval_path)
        processor.save_data(test_data, test_path)
        
        print(f"训练集: {len(train_data)} 条数据 -> {train_path}")
        print(f"验证集: {len(eval_data)} 条数据 -> {eval_path}")
        print(f"测试集: {len(test_data)} 条数据 -> {test_path}")
    else:
        # 保存转换后的数据
        processor.save_data(converted_data, args.output)
        print(f"保存数据到: {args.output}")
    
    print("数据处理完成！")


if __name__ == "__main__":
    main()