"""UCB controlled data transforms with dynamic augmentation selection."""

from typing import Any, Dict, Optional

import openpi.transforms as _transforms
from openpi.prompt_augmentation import PromptAugmenter


class UCBControlledPromptAugmentation(_transforms.DataTransformFn):
    """UCB controlled prompt augmentation transform.
    
    This transform can dynamically apply different language augmentation strategies
    based on UCB augmentation balancer selection.
    Note: This class does not use locking for multi-process data loading support.
    """
    
    def __init__(self, augmenter: PromptAugmenter):
        """Initialize UCB controlled prompt augmentation.
        
        Args:
            augmenter: Prompt augmenter instance
        """
        self.augmenter = augmenter
        self._current_augmentation_choice = None
    
    def set_augmentation_choice(self, choice: Optional[tuple[int, str]]):
        """Set current augmentation choice.
        
        Args:
            choice: UCB selected augmentation strategy, format: (augmentation_id, augmentation_type)
                   If None, no augmentation will be applied
        """
        # Set value directly without locking (safer in multi-process environment)
        self._current_augmentation_choice = choice
    
    def _apply_specific_augmentation(self, prompt: str, augmentation_type: str) -> str:
        """Apply specific type of augmentation.
        
        Args:
            prompt: Original prompt
            augmentation_type: Augmentation type
            
        Returns:
            Augmented prompt
        """
        if augmentation_type not in self.augmenter.augmentation_data:
            return prompt
        
        # Find matching prompt in specified augmentation data
        aug_data = self.augmenter.augmentation_data[augmentation_type]
        
        for category, prompts in aug_data.items():
            for prompt_pair in prompts:
                if prompt_pair["original_prompt"].strip().lower() == prompt.strip().lower():
                    return prompt_pair["new_prompt"]
        
        # Return original prompt if no match found
        return prompt
    
    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply UCB selected prompt augmentation.
        
        Args:
            data: Input data dictionary
            
        Returns:
            Augmented data dictionary
        """
        # Read value directly without locking (safer in multi-process environment)
        choice = self._current_augmentation_choice
        
        # If no augmentation choice is set, or choice is None, do not apply augmentation
        if choice is None:
            return data
        
        augmentation_id, augmentation_type = choice
        
        # If "none" type is selected, do not apply augmentation
        if augmentation_type == "none":
            return data
        
        # Apply specified augmentation
        if "prompt" in data:
            original_prompt = data["prompt"]
            
            # Apply corresponding augmentation based on augmentation type
            if augmentation_type in self.augmenter.augmentation_data:
                augmented_prompt = self._apply_specific_augmentation(
                    original_prompt, 
                    augmentation_type
                )
                data = data.copy()
                data["prompt"] = augmented_prompt
        
        return data


class UCBControlledDataLoader:
    """UCB controlled data loader wrapper.
    
    This class wraps the original data loader and provides interface for setting UCB augmentation choices.
    """
    
    def __init__(self, base_loader, ucb_transform: Optional[UCBControlledPromptAugmentation] = None):
        """Initialize UCB controlled data loader.
        
        Args:
            base_loader: Base data loader
            ucb_transform: UCB controlled prompt augmentation transform
        """
        self.base_loader = base_loader
        self.ucb_transform = ucb_transform
    
    def set_augmentation_choice(self, choice: Optional[tuple[int, str]]):
        """Set current augmentation choice.
        
        Args:
            choice: UCB selected augmentation strategy
        """
        if self.ucb_transform is not None:
            self.ucb_transform.set_augmentation_choice(choice)
    
    def data_config(self):
        """Return data configuration."""
        return self.base_loader.data_config()
    
    def __iter__(self):
        """Iterate data loader."""
        return iter(self.base_loader)