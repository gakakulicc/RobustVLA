import dataclasses
import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils
from jax import remat


from openpi.robust_util.img_util import (
    apply_random_augmentation
)

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision."""
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = 48

    # Adversarial training configuration
    adv_training_action: bool = True
    adv_training_image: bool = True
    
    clean_loss_weight: float = 1.0
    action_loss_weight: float = 1.0
    img_loss_weight: float = 1.0

    adv_epsilon_action: float = 0.03
    pgd_steps_action: int = 3           
    pgd_alpha_action: float = 0.01
    
    adv_epsilon_image: float = 8/255
    pgd_steps_image: int = 3
    pgd_alpha_image: float = 2/255

    use_data_augmentation: bool = False
    augmentation_prob: float = 0.1

    # Memory optimization options
    use_gradient_checkpointing: bool = True
    adv_batch_accumulation: bool = False
    max_adv_batch_size: int = 4

    @property
    @override
    def model_type(self) -> _model.ModelType:
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(gemma_params_filter)
            if "lora" not in self.action_expert_variant:
                filters.append(nnx.Not(action_expert_params_filter))
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(action_expert_params_filter)
            has_lora = True

        if has_lora:
            filters.append(nnx.Not(nnx_utils.PathRegex(".*lora.*")))
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)


class Pi0(_model.BaseModel):
    def __init__(self, config: Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
            )
        )
        llm.lazy_init(rngs=rngs, method="init")
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        self.config = config

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1])
            )
            ar_mask += [False] * image_tokens.shape[1]

        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]
            
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        
        state_token = self.state_proj(obs.state)[:, None, :]
        tokens.append(state_token)
        input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
        ar_mask += [True]

        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        action_tokens = self.action_in_proj(noisy_actions)
        time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
        action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
        action_time_tokens = self.action_time_mlp_in(action_time_tokens)
        action_time_tokens = nnx.swish(action_time_tokens)
        action_time_tokens = self.action_time_mlp_out(action_time_tokens)
        tokens.append(action_time_tokens)
        input_mask.append(jnp.ones(action_time_tokens.shape[:2], dtype=jnp.bool_))
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    def _forward_pass_base(self, obs, x_t_input, time):
        """Base forward pass with gradient checkpointing optimization"""
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(obs)
        suffix_tokens, suffix_mask, suffix_ar_mask = self.embed_suffix(obs, x_t_input, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        
        if self.config.use_gradient_checkpointing:
            @remat
            def _forward_checkpoint(prefix_tokens, suffix_tokens, attn_mask, positions):
                return self.PaliGemma.llm([prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions)
            (prefix_out, suffix_out), _ = _forward_checkpoint(prefix_tokens, suffix_tokens, attn_mask, positions)
        else:
            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions
            )
        
        return self.action_out_proj(suffix_out[:, -self.action_horizon:])

    def _compute_adversarial_action_loss(self, observation, time_expanded, noise, actions, time, rng):
        """Optimized adversarial action loss computation (L∞ norm)"""
        init_rng, step_rng = jax.random.split(rng)
        eta = jax.random.bernoulli(init_rng, 0.5, actions.shape) * 2 - 1  # {-1, 1}
        eta = eta * self.config.adv_epsilon_action
        
        def action_loss_fn(eta):
            x_t_adv = time_expanded * noise + (1 - time_expanded) * (actions + eta)
            u_t_adv = noise - (actions + eta)
            v_perturbed = self._forward_pass_base(observation, x_t_adv, time)
            return jnp.mean(jnp.square(v_perturbed - u_t_adv))
        
        # Use L∞ norm PGD
        for _ in range(self.config.pgd_steps_action):
            eta_stopped = jax.lax.stop_gradient(eta)
            loss, grad = jax.value_and_grad(action_loss_fn)(eta_stopped)
            
            # Sign gradient update
            eta = eta + self.config.pgd_alpha_action * jnp.sign(grad)
            
            # L∞ projection (clip to ±ε range)
            eta = jnp.clip(eta, -self.config.adv_epsilon_action, self.config.adv_epsilon_action)
        # Compute final adversarial sample
        x_t_adv = time_expanded * noise + (1 - time_expanded) * (actions + eta)
        u_t_adv = noise - (actions + eta)
        
        v_t_adv = self._forward_pass_base(observation, x_t_adv, time)
        adv_loss = jnp.mean(jnp.square(v_t_adv - u_t_adv), axis=-1)
        
        metrics = {
            "loss_adv_action": jnp.mean(adv_loss),
            "eta_norm": jnp.mean(jnp.linalg.norm(eta, axis=-1))
        }
        
        return adv_loss, metrics, eta
    

    def _compute_adversarial_image_loss(self, observation, x_t, u_t, time, rng):
        """Optimized image adversarial loss computation"""
        def image_loss_fn(delta_dict):
            adv_images = {
                k: jnp.clip(v + delta_dict.get(k, 0), -1, 1)
                for k, v in observation.images.items()
            }
            obs_perturbed = dataclasses.replace(observation, images=adv_images)
            v_t = self._forward_pass_base(obs_perturbed, x_t, time)
            return jnp.mean(jnp.square(v_t - u_t))
        
        # Initialize perturbations
        delta_dict = {}
        for idx, (k, v) in enumerate(observation.images.items()):
            if k.endswith("_rgb"):
                delta_dict[k] = jax.random.uniform(
                    jax.random.fold_in(rng, idx),
                    shape=v.shape,
                    minval=-self.config.adv_epsilon_image,
                    maxval=self.config.adv_epsilon_image
                )
        
        # PGD iterations
        for _ in range(self.config.pgd_steps_image):
            delta_stopped = jax.tree_map(jax.lax.stop_gradient, delta_dict)
            loss, grad_dict = jax.value_and_grad(image_loss_fn)(delta_stopped)
            
            # Update perturbations
            for k in delta_dict:
                delta_dict[k] = delta_dict[k] + self.config.pgd_alpha_image * jnp.sign(grad_dict[k])
                delta_dict[k] = jnp.clip(delta_dict[k], -self.config.adv_epsilon_image, self.config.adv_epsilon_image)
        
        # Compute adversarial loss
        adv_images = {k: jnp.clip(v + delta_dict.get(k, 0), -1, 1) for k, v in observation.images.items()}
        obs_adv = dataclasses.replace(observation, images=adv_images)
        v_t_adv = self._forward_pass_base(obs_adv, x_t, time)
        adv_loss = jnp.mean(jnp.square(v_t_adv - u_t), axis=-1)
        
        # Compute perturbation norm for monitoring
        avg_norm = jnp.mean(jnp.array([jnp.mean(jnp.abs(d)) for d in delta_dict.values()]))
        
        metrics = {
            "loss_adv_image": jnp.mean(adv_loss),
            "image_perturb_norm": avg_norm
        }
        
        return adv_loss, metrics

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> tuple[at.Float[at.Array, "*b"], dict]:
        return self._compute_loss_internal(rng, observation, actions, train=train)[0:2]
    
    def _compute_loss_internal(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> tuple[at.Float[at.Array, "*b"], dict, at.Float[at.Array, "*b"] | None]:
        preprocess_rng, noise_rng, time_rng, adv_rng, image_aug_rng = jax.random.split(rng, 5)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        if train and self.config.use_data_augmentation and self.config.augmentation_prob > 0:
            apply_aug = jax.random.bernoulli(image_aug_rng, self.config.augmentation_prob)
            
            def maybe_apply_augmentation(images, key):
                """Apply random augmentation to each camera image"""
                augmented_images = {}
                keys = jax.random.split(key, num=len(images))
                for (cam_name, img), subkey in zip(images.items(), keys):
                    augmented_images[cam_name] = apply_random_augmentation(img, subkey)
                return augmented_images

            # Apply conditional augmentation
            augmented_images = jax.lax.cond(
                apply_aug,
                lambda: maybe_apply_augmentation(observation.images, image_aug_rng),
                lambda: observation.images
            )
            observation = observation.replace(images=augmented_images)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # Base loss computation
        v_t = self._forward_pass_base(observation, x_t, time)
        clean_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        
        total_loss = clean_loss * self.config.clean_loss_weight
        metrics = {"loss_clean": jnp.mean(clean_loss)}
        
        # Initialize visual adversarial loss
        adv_loss_image = None
        
        if train:    
            # Action adversarial training
            if self.config.adv_training_action:
                adv_loss_action, adv_metrics, eta = self._compute_adversarial_action_loss(
                    observation, time_expanded, noise, actions, time, jax.random.fold_in(adv_rng, 0)
                )
                total_loss = total_loss + adv_loss_action * self.config.action_loss_weight
                metrics.update(adv_metrics)
            
            # Image adversarial training
            if self.config.adv_training_image:
                adv_loss_image, img_metrics = self._compute_adversarial_image_loss(
                    observation, x_t, u_t, time, jax.random.fold_in(adv_rng, 1)
                )
                total_loss = total_loss + adv_loss_image * self.config.img_loss_weight
                metrics.update(img_metrics)

        visual_adv_loss = None
        if train and self.config.adv_training_image:
            visual_adv_loss = adv_loss_image
        
        return total_loss, metrics, visual_adv_loss

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> _model.Actions:
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens], mask=full_attn_mask, positions=positions, kv_cache=kv_cache
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0