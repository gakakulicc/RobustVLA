import json
import random
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np


class PromptAugmenter:
    """提示词随机增强器，用于在训练过程中随机替换原始提示词"""
    
    def __init__(self, prompts_dir: str, augmentation_prob: float = 0.5):
        """
        初始化提示词增强器
        
        Args:
            prompts_dir: 包含增强提示词JSON文件的目录路径
            augmentation_prob: 应用增强的概率 (0.0-1.0)
        """
        self.prompts_dir = Path(prompts_dir)
        self.augmentation_prob = augmentation_prob
        self.augmentation_data = self._load_augmentation_data()
        
    def _load_augmentation_data(self) -> Dict[str, Dict]:
        """加载所有增强数据文件（除了blank.json）"""
        augmentation_data = {}
        
        for json_file in self.prompts_dir.glob("*.json"):
            if json_file.name == "blank.json":
                continue
                
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    augmentation_data[json_file.stem] = data
                    print(f"Loaded augmentation data from {json_file.name}")
            except Exception as e:
                print(f"Warning: Failed to load {json_file.name}: {e}")
                
        return augmentation_data
    
    def _find_matching_prompt(self, original_prompt: str) -> Optional[str]:
        """在增强数据中查找匹配的原始提示词并返回增强版本"""
        for aug_type, aug_data in self.augmentation_data.items():
            for category, prompts in aug_data.items():
                for prompt_pair in prompts:
                    if prompt_pair["original_prompt"].strip().lower() == original_prompt.strip().lower():
                        return prompt_pair["new_prompt"]
        return None
    
    def augment_prompt(self, prompt: str) -> str:
        """
        对给定的提示词进行随机增强
        
        Args:
            prompt: 原始提示词
            
        Returns:
            增强后的提示词（如果找到匹配且满足概率条件）或原始提示词
        """
        # 检查是否应用增强
        if random.random() > self.augmentation_prob:
            return prompt
            
        # 查找匹配的增强提示词
        augmented_prompt = self._find_matching_prompt(prompt)
        
        if augmented_prompt is not None:
            return augmented_prompt
        else:
            return prompt
    
    def get_augmentation_stats(self) -> Dict:
        """获取增强数据的统计信息"""
        stats = {
            "total_files": len(self.augmentation_data),
            "augmentation_prob": self.augmentation_prob,
            "categories": {}
        }
        
        for aug_type, aug_data in self.augmentation_data.items():
            stats["categories"][aug_type] = {
                "total_categories": len(aug_data),
                "total_prompts": sum(len(prompts) for prompts in aug_data.values())
            }
            
        return stats