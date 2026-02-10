import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import jax
import jax.numpy as jnp
import jax.random as random
from jax import lax

from openpi.robust_util.img_util import apply_random_augmentation

logger = logging.getLogger("openpi")


class UCBAugmentationBalancer:
    """RobustVLA-SW-UCB: Scale-Invariant, Improvement-Aware, and Non-Stationary Bandits for Automatic Perturbation Balancing
    
    This class implements the UCB algorithm described in the paper for balancing visual and linguistic augmentations
    during VLA training. It maintains statistics for each augmentation type and selects augmentations based on
    their learnable improvement potential.
    """
    
    def __init__(
        self,
        window_size: int = 100,
        exploration_coeff: float = 1.0,
        ema_decay: float = 0.9,
        modality_floor_prob: float = 0.01,
        epsilon: float = 1e-6,
        prompt_augmentation_dir: str = "./prompts"
    ):
        """
        Args:
            window_size: Sliding window size for non-stationary handling
            exploration_coeff: Exploration coefficient alpha in UCB formula
            ema_decay: Exponential moving average decay rate beta
            modality_floor_prob: Minimum probability for each modality
            epsilon: Numerical stability constant
            prompt_augmentation_dir: Directory containing language augmentation JSON files
        """
        self.window_size = window_size
        self.exploration_coeff = exploration_coeff
        self.ema_decay = ema_decay
        self.modality_floor_prob = modality_floor_prob
        self.epsilon = epsilon
        
        # Define augmentation types (corresponding to apply_random_augmentation in img_util.py)
        self.visual_augmentations = [
            'light_intensity_adjustment',
            'simulate_light_direction', 
            'add_shadow',
            'simulate_blur',
            'add_scratch_and_stain',
            'image_shift',
            'image_rotation'
        ]
        
        # Language augmentations (3 types from ./prompts)
        self.language_augmentations = ['adv', 'sentence', 'word']
        
        # Total arms: 7 visual + 3 language + 1 no_augmentation = 11 arms
        self.all_augmentations = self.visual_augmentations + self.language_augmentations + ['no_augmentation']
        self.num_arms = len(self.all_augmentations)
        
        # Load language augmentation data
        self.language_aug_data = self._load_language_augmentations(prompt_augmentation_dir)
        
        # Initialize UCB statistics
        self._reset_statistics()
        
        # Step counter for random key generation
        self.step_count = 0
        
        logger.info(f"Initialized UCB Augmentation Balancer with {self.num_arms} arms: {self.all_augmentations}")
    
    def _load_language_augmentations(self, prompt_dir: str) -> Dict[str, Dict]:
        """Load language augmentation data from JSON files"""
        prompt_path = Path(prompt_dir)
        aug_data = {}
        
        for aug_type in self.language_augmentations:
            json_file = prompt_path / f"{aug_type}.json"
            if json_file.exists():
                with open(json_file, 'r', encoding='utf-8') as f:
                    aug_data[aug_type] = json.load(f)
                logger.info(f"Loaded {aug_type} augmentations from {json_file}")
            else:
                logger.warning(f"Language augmentation file not found: {json_file}")
                aug_data[aug_type] = {}
        
        return aug_data
    
    def _reset_statistics(self):
        """Reset all UCB statistics"""
        # Exponential moving average statistics
        self.mu = jnp.zeros(self.num_arms)  # Mean loss for each arm
        self.sigma = jnp.ones(self.num_arms)  # Standard deviation for each arm
        
        # Sliding window statistics
        self.window_counts = jnp.zeros(self.num_arms, dtype=jnp.int32)  # Counts in current window
        self.window_rewards = jnp.zeros(self.num_arms)  # Sum of rewards in current window
        
        # History buffer for sliding window (store last window_size selections)
        self.history_buffer = []
        
        # Step counter
        self.step = 0
        
        logger.info("Reset UCB statistics")
    
    def _compute_standardized_improvement_reward(self, arm_idx: int, current_loss: float) -> float:
        """Compute standardized improvement reward as defined in Equation (3)
        
        r_n(i) = clip((μ_{n-1}(i) - L_n(i)) / (σ_{n-1}(i) + ε), 0, 1)
        """
        prev_mean = self.mu[arm_idx]
        prev_std = self.sigma[arm_idx]
        
        # Compute improvement (previous mean - current loss)
        improvement = prev_mean - current_loss
        
        # Standardize by previous standard deviation
        standardized_improvement = improvement / (prev_std + self.epsilon)
        
        # Clip to [0, 1] range
        reward = jnp.clip(standardized_improvement, 0.0, 1.0)
        
        return float(reward)
    
    def _update_ema_statistics(self, arm_idx: int, current_loss: float):
        """Update exponential moving average statistics"""
        # Update mean: μ_n(i) = (1-β) * μ_{n-1}(i) + β * L_n(i)
        new_mu = (1 - self.ema_decay) * self.mu[arm_idx] + self.ema_decay * current_loss
        
        # Update variance: s_n(i) = (1-β) * s_{n-1}(i) + β * (L_n(i) - μ_n(i))^2
        variance_term = (current_loss - new_mu) ** 2
        new_variance = (1 - self.ema_decay) * (self.sigma[arm_idx] ** 2) + self.ema_decay * variance_term
        new_sigma = jnp.sqrt(jnp.maximum(new_variance, self.epsilon))
        
        # Update statistics
        self.mu = self.mu.at[arm_idx].set(new_mu)
        self.sigma = self.sigma.at[arm_idx].set(new_sigma)
    
    def _update_sliding_window(self, arm_idx: int, reward: float):
        """Update sliding window statistics"""
        # Add current selection to history
        self.history_buffer.append((arm_idx, reward))
        
        # Remove old entries if window is full
        if len(self.history_buffer) > self.window_size:
            self.history_buffer.pop(0)
        
        # Recompute window statistics
        window_counts = jnp.zeros(self.num_arms, dtype=jnp.int32)
        window_rewards = jnp.zeros(self.num_arms)
        
        for hist_arm, hist_reward in self.history_buffer:
            window_counts = window_counts.at[hist_arm].add(1)
            window_rewards = window_rewards.at[hist_arm].add(hist_reward)
        
        self.window_counts = window_counts
        self.window_rewards = window_rewards
    
    def _compute_ucb_indices(self) -> jnp.ndarray:
        """Compute UCB indices as defined in Equation (4)
        
        UCB_n(i) = Q̂_n^(w)(i) + α * sqrt(log(Σ_j N_n^(w)(j)) / max(1, N_n^(w)(i)))
        """
        # Compute empirical means Q̂_n^(w)(i)
        empirical_means = jnp.where(
            self.window_counts > 0,
            self.window_rewards / self.window_counts,
            0.0
        )
        
        # Compute exploration bonus
        total_counts = jnp.sum(self.window_counts)
        log_total = jnp.log(jnp.maximum(total_counts, 1))
        
        exploration_bonus = self.exploration_coeff * jnp.sqrt(
            log_total / jnp.maximum(self.window_counts, 1)
        )
        
        # Compute UCB indices
        ucb_indices = empirical_means + exploration_bonus
        
        return ucb_indices
    
    def select_augmentation(self) -> Tuple[int, str]:
        """Select augmentation using UCB algorithm with modality floor
        
        Returns:
            Tuple of (arm_index, augmentation_name)
        """
        # Generate random key for this selection
        self.step_count += 1
        rng_key = random.PRNGKey(self.step_count)
        
        # Compute UCB indices
        ucb_indices = self._compute_ucb_indices()
        
        # Apply modality floor: ensure minimum probability for visual and language modalities
        rng1, rng2 = random.split(rng_key)
        
        # Check if we should use floor exploration
        use_floor = random.uniform(rng1) < (2 * self.modality_floor_prob)  # 2 modalities
        
        if use_floor:
            # Randomly choose between visual and language modality
            modality_choice = random.randint(rng2, (), 0, 2)
            
            if modality_choice == 0:  # Visual modality
                visual_indices = list(range(len(self.visual_augmentations)))
                arm_idx = random.choice(rng2, jnp.array(visual_indices))
            else:  # Language modality
                lang_start_idx = len(self.visual_augmentations)
                lang_indices = list(range(lang_start_idx, lang_start_idx + len(self.language_augmentations)))
                arm_idx = random.choice(rng2, jnp.array(lang_indices))
        else:
            # Use UCB selection
            arm_idx = jnp.argmax(ucb_indices)
        
        arm_idx = int(arm_idx)
        augmentation_name = self.all_augmentations[arm_idx]
        
        return arm_idx, augmentation_name
    
    def apply_augmentation(self, batch, augmentation_choice):
        """Apply the selected augmentation to the training batch
        
        Args:
            batch: Training batch tuple of (observation, actions)
            augmentation_choice: Tuple of (arm_index, augmentation_name)
            
        Returns:
            Augmented batch tuple
        """
        arm_idx, augmentation_name = augmentation_choice
        
        # Generate random key for augmentation
        rng_key = random.PRNGKey(self.step_count + arm_idx)
        
        # Handle tuple batch format (observation, actions)
        if isinstance(batch, tuple) and len(batch) == 2:
            observation, actions = batch
            augmented_observation = observation
            augmented_actions = actions
        
            if augmentation_name == 'no_augmentation':
                # No augmentation applied
                return batch
            elif augmentation_name in self.visual_augmentations:
                 # Apply visual augmentation to images in observation
                 if hasattr(observation, 'images') and observation.images is not None:
                     rng_key, sub_key = random.split(rng_key)
                     try:
                         # observation.images is a dict with camera names as keys
                         augmented_images = {}
                         for camera_name, camera_images in observation.images.items():
                             rng_key, camera_key = random.split(rng_key)
                             augmented_images[camera_name] = apply_random_augmentation(
                                 camera_images, camera_key, augmentation_type=augmentation_name
                             )
                         
                         # Create new observation with augmented images
                         import dataclasses
                         augmented_observation = dataclasses.replace(observation, images=augmented_images)
                         logger.debug(f"Applied visual augmentation: {augmentation_name}")
                         return (augmented_observation, actions)
                     except Exception as e:
                         logger.warning(f"Visual augmentation {augmentation_name} failed: {e}")
                         # Return original batch if augmentation fails
                         return batch
                 return batch
            elif augmentation_name in self.language_augmentations:
                # Apply language augmentation to prompts in observation
                # Since observation only has tokenized_prompt, we need to work with the batch data differently
                # The language augmentation should be applied at the data loading stage, not here
                # For now, we'll log that language augmentation is not supported at this stage
                logger.debug(f"Language augmentation ({augmentation_name}) will be handled by UCB-controlled RandomPromptAugmentation in data transforms")
                # logger.debug(f"Current observation has tokenized_prompt: {hasattr(observation, 'tokenized_prompt')}")
                # logger.debug(f"Current observation has text field: {hasattr(observation, 'text')}")
                
                # Return original batch since language augmentation needs to happen earlier in the pipeline
                return batch
            
            return batch
        else:
            # Handle non-tuple batch format (fallback)
            logger.warning(f"Unexpected batch format: {type(batch)}")
            return batch
    
    def _apply_language_augmentation(self, text_list: List[str], augmentation_name: str, rng_key) -> List[str]:
        """Apply language augmentation to text list
        
        Args:
            text_list: List of text strings to augment
            augmentation_name: Type of language augmentation ('adv', 'sentence', 'word')
            rng_key: JAX random key
            
        Returns:
            List of augmented text strings
        """
        if augmentation_name not in self.language_aug_data:
            logger.warning(f"No augmentation data found for {augmentation_name}")
            return text_list
        
        aug_data = self.language_aug_data[augmentation_name]
        if not aug_data:
            logger.warning(f"Empty augmentation data for {augmentation_name}")
            return text_list
        
        augmented_texts = []
        
        for i, text in enumerate(text_list):
            # Generate a unique key for each text
            text_key = random.fold_in(rng_key, i)
            
            if augmentation_name == 'adv':
                # Adversarial augmentation: use adversarial prompts from JSON
                if 'libero_object' in aug_data:
                    libero_data = aug_data['libero_object']
                    if libero_data:
                        # Find matching original prompt or use random one
                        matching_item = None
                        for item in libero_data:
                            if item.get('original_prompt', '').lower() in text.lower():
                                matching_item = item
                                break
                        
                        if matching_item:
                            augmented_text = matching_item.get('new_prompt', text)
                        else:
                            # Use random adversarial prompt if no match found
                            item_idx = random.randint(text_key, (), 0, len(libero_data))
                            selected_item = libero_data[int(item_idx)]
                            augmented_text = selected_item.get('new_prompt', text)
                        
                        augmented_texts.append(augmented_text)
                    else:
                        augmented_texts.append(text)
                else:
                    augmented_texts.append(text)
                    
            elif augmentation_name == 'sentence':
                # Sentence-level augmentation: replace with paraphrased sentences
                if 'libero_object' in aug_data:
                    libero_data = aug_data['libero_object']
                    if libero_data:
                        # Find matching original prompt or use random one
                        matching_item = None
                        for item in libero_data:
                            if item.get('original_prompt', '').lower() in text.lower():
                                matching_item = item
                                break
                        
                        if matching_item:
                            augmented_text = matching_item.get('new_prompt', text)
                        else:
                            # Use random paraphrased sentence if no match found
                            item_idx = random.randint(text_key, (), 0, len(libero_data))
                            selected_item = libero_data[int(item_idx)]
                            augmented_text = selected_item.get('new_prompt', text)
                        
                        augmented_texts.append(augmented_text)
                    else:
                        augmented_texts.append(text)
                else:
                    augmented_texts.append(text)
                    
            elif augmentation_name == 'word':
                # Word-level augmentation: replace with synonym-based variations
                if 'libero_object' in aug_data:
                    libero_data = aug_data['libero_object']
                    if libero_data:
                        # Find matching original prompt or use random one
                        matching_item = None
                        for item in libero_data:
                            if item.get('original_prompt', '').lower() in text.lower():
                                matching_item = item
                                break
                        
                        if matching_item:
                            augmented_text = matching_item.get('new_prompt', text)
                        else:
                            # Use random word-level variation if no match found
                            item_idx = random.randint(text_key, (), 0, len(libero_data))
                            selected_item = libero_data[int(item_idx)]
                            augmented_text = selected_item.get('new_prompt', text)
                        
                        augmented_texts.append(augmented_text)
                    else:
                        augmented_texts.append(text)
                else:
                    augmented_texts.append(text)
            else:
                # Unknown augmentation type
                augmented_texts.append(text)
        
        return augmented_texts
    
    def update_statistics(self, arm_idx: int, current_loss: float):
        """Update UCB statistics after observing loss
        
        Args:
            arm_idx: Index of the selected arm
            current_loss: Observed loss for this arm
        """
        # Compute standardized improvement reward
        reward = self._compute_standardized_improvement_reward(arm_idx, current_loss)
        
        # Update EMA statistics
        self._update_ema_statistics(arm_idx, current_loss)
        
        # Update sliding window
        self._update_sliding_window(arm_idx, reward)
        
        # Increment step counter
        self.step += 1
        
        # Log statistics periodically
        if self.step % 100 == 0:
            logger.info(
                f"UCB Step {self.step}: arm={arm_idx} ({self.all_augmentations[arm_idx]}), "
                f"loss={current_loss:.4f}, reward={reward:.4f}, "
                f"mu={self.mu[arm_idx]:.4f}, sigma={self.sigma[arm_idx]:.4f}"
            )
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get current UCB statistics for logging"""
        ucb_indices = self._compute_ucb_indices()
        
        stats = {
            'ucb_step': self.step,
            'ucb_indices': ucb_indices.tolist(),
            'arm_means': self.mu.tolist(),
            'arm_stds': self.sigma.tolist(),
            'window_counts': self.window_counts.tolist(),
            'window_rewards': self.window_rewards.tolist(),
        }
        
        # Add per-arm statistics
        for i, aug_name in enumerate(self.all_augmentations):
            stats[f'ucb_{aug_name}_index'] = float(ucb_indices[i])
            stats[f'ucb_{aug_name}_mean'] = float(self.mu[i])
            stats[f'ucb_{aug_name}_std'] = float(self.sigma[i])
            stats[f'ucb_{aug_name}_count'] = int(self.window_counts[i])
        
        return stats