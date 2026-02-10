import dataclasses
import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils
from jax import remat

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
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

    # 对抗训练配置
    adv_training_action: bool = True      # 动作空间对抗训练
    adv_training_image: bool = False       # 图像空间对抗训练
    
    action_loss_weight: float = 1.0
    img_loss_weight: float = 1.0


    adv_epsilon_action: float = 5       # 动作扰动幅度(L2)
    pgd_steps_action: int = 3           
    pgd_alpha_action: int = 0.1
    
    adv_epsilon_image: float = 8/255      # 图像扰动幅度(L∞)
    pgd_steps_image: int = 3              # 图像PGD迭代次数
    pgd_alpha_image: float = 2/255        # 图像PGD步长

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
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)


class Pi0(_model.BaseModel):
    def __init__(self, config: Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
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
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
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
        # add a single state token
        state_token = self.state_proj(obs.state)[:, None, :]
        tokens.append(state_token)
        input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
        # image/language inputs do not attend to state or actions
        ar_mask += [True]

        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        # mix timestep + action information using an MLP
        action_tokens = self.action_in_proj(noisy_actions)
        time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
        action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
        action_time_tokens = self.action_time_mlp_in(action_time_tokens)
        action_time_tokens = nnx.swish(action_time_tokens)
        action_time_tokens = self.action_time_mlp_out(action_time_tokens)
        tokens.append(action_time_tokens)
        input_mask.append(jnp.ones(action_time_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask
    
    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:

        preprocess_rng, noise_rng, eta_rng, time_rng = jax.random.split(rng, 4)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        def forward_pass(obs, x_t_input):
            prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(obs)
            suffix_tokens, suffix_mask, suffix_ar_mask = self.embed_suffix(obs, x_t_input, time)
            input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
            ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
            attn_mask = make_attn_mask(input_mask, ar_mask)
            positions = jnp.cumsum(input_mask, axis=1) - 1
            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions
            )
            return self.action_out_proj(suffix_out[:, -self.action_horizon:])
        
        @remat
        def forward_pass_remat(obs, x_t_input):
            return forward_pass(obs, x_t_input)

        v_t = forward_pass_remat(observation, x_t)
        clean_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        total_loss = clean_loss
        metrics = {"loss_clean": jnp.mean(clean_loss)}
        
        if train:

            adv_loss_action = jnp.zeros_like(time)
            adv_loss_image = jnp.zeros_like(time)

            #action adv
            if self.config.adv_training_action:
                
                eta_init = jax.random.normal(noise_rng, x_t.shape) 
                eta_init = eta_init * self.config.adv_epsilon_action / jnp.linalg.norm(eta_init, axis=-1, keepdims=True)
                
                #for x_t
                def action_perturb_loss(eta):
                    perturbed_x_t = x_t + eta
                    v_perturbed = forward_pass_remat(observation, perturbed_x_t)
                    return jnp.mean(jnp.square(v_perturbed - u_t))
                
                def adv_pgd_step(carry, _):
                    eta, best_loss = carry
                    loss, grad = jax.value_and_grad(action_perturb_loss)(eta)
                    # Adam
                    m = self.config.pgd_alpha_action * grad / (jnp.linalg.norm(grad, axis=-1, keepdims=True) + 1e-8)
                    new_eta = eta + m
                    # L2-norm
                    eta_norm = jnp.linalg.norm(new_eta, axis=-1, keepdims=True)
                    new_eta = jnp.where(eta_norm > self.config.adv_epsilon_action,
                                        new_eta * (self.config.adv_epsilon_action / eta_norm),
                                        new_eta)
                    new_best_loss = jnp.minimum(loss, best_loss)
                    return (new_eta, new_best_loss), None
                
                (eta_adv, _), _ = jax.lax.scan(
                    adv_pgd_step,
                    (eta_init, jnp.inf),
                    None,
                    length=self.config.pgd_steps_action
                )

                def cosine_similarity(a: jnp.ndarray, b: jnp.ndarray, axis: int = -1, eps: float = 1e-8):
                    a_norm = jnp.linalg.norm(a, axis=axis, keepdims=True)
                    b_norm = jnp.linalg.norm(b, axis=axis, keepdims=True)
                    dot_product = jnp.sum(a * b, axis=axis, keepdims=True)
                    return dot_product / (a_norm * b_norm + eps)

                cos_sim = cosine_similarity(eta_adv, v_t - u_t)

                v_t_adv_action = forward_pass_remat(observation, x_t + eta_adv)
                adv_loss_action = jnp.mean(jnp.square(v_t_adv_action - u_t), axis=-1)
                
                metrics.update({
                    "loss_adv_action" : jnp.mean(adv_loss_action),
                    "avg_cos_sim" : jnp.mean(cos_sim)
                })
                total_loss = total_loss + adv_loss_action * self.config.action_loss_weight


                #for u_t
                # delta = 5
                # lambda_adv = 1.0
                # # eta_init = u_t - v_t
                # eta_init = jax.random.normal(rng, v_t.shape)
                # eta_init = eta_init / (jnp.linalg.norm(eta_init, axis=-1, keepdims=True) + 1e-8) * delta
                # # η does not affect gradient through v
                # # v_t_stop = jax.lax.stop_gradient(v_t)

                # def perturb_loss(v_perturbed, u):
                #     return jnp.mean(jnp.square(v_perturbed - u))
                
                # def adversarial_eta(v, u, eta_init, loss_fn, step_size=1e-1, iters=10):
                #     eta = eta_init
                #     m = jnp.zeros_like(eta)
                #     beta1 = 0.9
                #     for i in range(iters):
                #         def loss_wrt_eta(e):
                #             return loss_fn((v + e), u)

                #         grad_eta = jax.grad(loss_wrt_eta)(eta)
                #         m = beta1 * m + (1 - beta1) * grad_eta
                #         m_hat = m / (1 - beta1 ** (i + 1))  # bias correction

                #         eta = eta + step_size * m_hat
                #         # 投影回 L2 ball
                #         norm = jnp.linalg.norm(eta, axis=-1, keepdims=True)
                #         eta = jnp.where(norm > delta, eta * (delta / norm), eta)
                #     return eta

                # eta_adv = adversarial_eta(v_t, u_t, eta_init, perturb_loss, step_size=1e-1, iters=10)
                # adv_loss_action = jnp.mean(jnp.square(v_t + eta_adv - u_t), axis=-1)

            #obs/env adv
            if self.config.adv_training_image:
                def image_perturb_loss(image_perturb):
                    adv_images = {
                        k: v.at[..., :3].add(image_perturb[k]).clip(-1, 1)
                        for k, v in observation.images.items()
                        if k.endswith("_rgb")
                    }
                    obs_perturbed = dataclasses.replace(observation, images=adv_images)
                    v_t = forward_pass(obs_perturbed, x_t)
                    return jnp.mean(jnp.square(v_t - u_t))
                
                def img_pgd_step(carry, _):
                    delta, alpha = carry
                    loss, grad = jax.value_and_grad(image_perturb_loss)(delta)
                    delta = delta + alpha * jnp.sign(grad)
                    delta = jnp.clip(delta, -self.config.adv_epsilon_image, self.config.adv_epsilon_image)
                    return (delta, alpha), None

                #init
                delta_dict = {
                    k: jax.random.uniform(
                        jax.random.fold_in(rng, idx),
                        shape=v[..., :3].shape,
                        minval=-self.config.adv_epsilon_image,
                        maxval=self.config.adv_epsilon_image
                    )
                    for idx, (k, v) in enumerate(observation.images.items())
                    if k.endswith("_rgb")
                }

                alpha = self.config.adv_epsilon_image / self.config.pgd_steps_image * 2
                delta_image, _ = jax.lax.scan(
                    img_pgd_step,
                    (jnp.zeros_like(delta_dict), alpha),
                    None,
                    length=self.config.pgd_steps_image
                )
                
                adv_images = {
                    k: v.at[..., :3].add(delta_image) for k, v in observation.images.items()
                }
                v_t_adv_image = forward_pass_remat(
                    dataclasses.replace(observation, images=adv_images), x_t)
                adv_loss_image = jnp.mean(jnp.square(v_t_adv_image - u_t), axis=-1)

                norms = [jnp.mean(jnp.abs(d)) for d in delta_image.values()]
                avg_norm = sum(norms) / len(norms)

                metrics.update({
                    "loss_adv_image": jnp.mean(adv_loss_image),
                    "image_perturb_norm": avg_norm
                })
                total_loss = total_loss + adv_loss_image * self.config.img_loss_weight

        

        return total_loss, metrics

    # @override
    # def compute_loss(
    #     self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    # ) -> at.Float[at.Array, "*b ah"]:
    #     preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    #     observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

    #     batch_shape = actions.shape[:-2]
    #     noise = jax.random.normal(noise_rng, actions.shape)
    #     time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
    #     time_expanded = time[..., None, None]
    #     x_t = time_expanded * noise + (1 - time_expanded) * actions
    #     u_t = noise - actions

    #     # one big forward pass of prefix + suffix at once
    #     prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
    #     suffix_tokens, suffix_mask, suffix_ar_mask = self.embed_suffix(observation, x_t, time)
    #     input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    #     ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    #     attn_mask = make_attn_mask(input_mask, ar_mask)
    #     positions = jnp.cumsum(input_mask, axis=1) - 1
    #     (prefix_out, suffix_out), _ = self.PaliGemma.llm(
    #         [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions
    #     )
    #     v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

    #     perturbation_dir = jax.random.normal(noise_rng, actions.shape)

    #     dot_product = jnp.sum(perturbation_dir * v_t, axis=-1, keepdims=True)

    #     # Gram-Schmidt
    #     perturbation_dir = perturbation_dir - (dot_product / jnp.sum(v_t * v_t, axis=-1, keepdims=True)) * v_t
    #     perturbation_dir = perturbation_dir / jnp.linalg.norm(perturbation_dir, axis=-1, keepdims=True)
    #     alpha = 0

    #     v_t = v_t + alpha * perturbation_dir

    #     return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> _model.Actions:
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens], mask=full_attn_mask, positions=positions, kv_cache=kv_cache
            )
            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
