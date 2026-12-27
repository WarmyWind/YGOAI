"""P2 Agent architecture: zero-leak PTIE, frozen card priors + adapter, GRU, FiLM, HL-Gauss, Belief Head."""
from dataclasses import dataclass
from functools import partial
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from ygoai.rl.jax.belief import NUM_DECK_CLASSES, NUM_THREAT_CLASSES
from ygoai.rl.jax.modules import (
    BatchRenorm,
    GLUMlp,
    MLP,
    bytes_to_bin,
    decode_id,
    make_bin_params,
)
from ygoai.rl.jax.rwkv import Rwkv6SelfAttention
from ygoai.rl.jax.transformer import EncoderLayer, LlamaEncoderLayer, PositionalEncoding

default_embed_init = nn.initializers.uniform(scale=0.001)
default_fc_init1 = nn.initializers.uniform(scale=0.001)
default_fc_init2 = nn.initializers.uniform(scale=0.001)


def _embed_fp32_gather(
    num_embeddings: int,
    features: int,
    dtype: Optional[jnp.dtype] = None,
    param_dtype: jnp.dtype = jnp.float32,
    embedding_init=default_embed_init,
    name: Optional[str] = None,
):
    """Gather embeddings in FP32 on GPU to avoid BF16 atomicCAS spin-loops; clip OOB indices so TPU gather never emits NaN."""
    force_fp32 = jax.default_backend() == "gpu"
    eff_dtype = jnp.float32 if force_fp32 else (dtype or jnp.float32)
    emb = nn.Embed(
        num_embeddings,
        features,
        dtype=eff_dtype,
        param_dtype=param_dtype,
        embedding_init=embedding_init,
        name=name,
    )
    max_idx = max(0, int(num_embeddings) - 1)
    if dtype is None or eff_dtype == dtype:
        return lambda idx: emb(jnp.clip(idx, 0, max_idx))
    return lambda idx: emb(jnp.clip(idx, 0, max_idx)).astype(dtype)

# Byte widths of the 14 CardEncoder features in ygopro's (N_cards, 41) tensor
_CARD_BYTE_WIDTHS = (2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 25)
_MASK_BYTE_INDICES = tuple(i for i, w in enumerate(_CARD_BYTE_WIDTHS) for _ in range(w))


def mask_raw_cards(x_cards: jnp.ndarray, mask: Optional[jnp.ndarray]) -> jnp.ndarray:
    """Zero out masked raw card bytes before any encoder layer to enforce zero information leakage."""
    if mask is None:
        return x_cards
    idx = jnp.asarray(_MASK_BYTE_INDICES, dtype=jnp.int32)
    byte_mask = jnp.take(mask, idx, axis=-1)
    return jnp.where(byte_mask == 1, x_cards, jnp.zeros_like(x_cards))


def mask_raw_card_ext(x_ext: jnp.ndarray, mask: Optional[jnp.ndarray]) -> jnp.ndarray:
    """PTIE zero-leak barrier for 16B obs:card_ext_: hidden opponent cards expose ONLY public B2 bits (0xFA)."""
    xe = jnp.asarray(x_ext, dtype=jnp.uint8)
    if mask is None:
        return xe
    is_vis = mask[..., 0:1] == 1
    has_loc = mask[..., 1:2] == 1
    pub_mask = jnp.zeros((16,), dtype=jnp.uint8).at[2].set(jnp.uint8(0xFA))
    return jnp.where(is_vis, xe, jnp.where(has_loc, xe & pub_mask, jnp.zeros_like(xe)))


def get_encoder_layer_cls(noam, n_heads, dtype, param_dtype):
    if noam:
        return LlamaEncoderLayer(n_heads, dtype=dtype, param_dtype=param_dtype, rope=False)
    return EncoderLayer(n_heads, dtype=dtype, param_dtype=param_dtype)


class ActionEncoderV1(nn.Module):
    channels: int = 128
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x):
        c = self.channels
        div = 8
        embed = partial(
            _embed_fp32_gather,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            embedding_init=default_embed_init,
        )
        return [
            embed(30, c // div)(x[:, :, 0]),
            embed(10, c // div)(x[:, :, 1]),
            embed(3, c // div // 2)(x[:, :, 2]),
            embed(256, c // div * 2)(x[:, :, 3]),
            embed(4, c // div // 2)(x[:, :, 4]),
            embed(9, c // div)(x[:, :, 5]),
            embed(13, c // div // 2)(x[:, :, 6]),
            embed(31, c // div)(x[:, :, 7]),
            embed(10, c // div // 2)(x[:, :, 8]),
        ]


class CardEncoderP2(nn.Module):
    channels: int = 128
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32
    version: int = 2

    @nn.compact
    def __call__(self, x_id, x, mask):
        c = self.channels
        mlp = partial(MLP, dtype=self.dtype, param_dtype=self.param_dtype)
        layer_norm = partial(nn.LayerNorm, use_scale=True, use_bias=True, dtype=self.dtype)
        embed = partial(
            _embed_fp32_gather,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            embedding_init=default_embed_init,
        )
        fc_embed = partial(nn.Dense, use_bias=False, dtype=self.dtype, param_dtype=self.param_dtype)

        num_fc = mlp((c // 8,), last_lin=False)
        bin_points, bin_intervals = make_bin_params(n_bins=32)
        num_transform = lambda v: num_fc(bytes_to_bin(v.astype(jnp.float32), bin_points, bin_intervals).astype(self.dtype))

        x1 = x[:, :, :10].astype(jnp.int32)
        x2 = x[:, :, 10:]

        x_loc = x1[:, :, 0]
        x_seq = x1[:, :, 1]
        c_mask = (x_loc == 0).at[:, 0].set(False)

        x_owner = embed(2, c // 16)(x1[:, :, 2])
        x_position = embed(9, c // 16)(x1[:, :, 3])
        x_overley = embed(2, c // 16)(x1[:, :, 4])
        x_attribute = embed(8, c // 16)(x1[:, :, 5])
        x_race = embed(27, c // 16)(x1[:, :, 6])
        x_level = embed(14, c // 16)(x1[:, :, 7])
        x_counter = embed(16, c // 16)(x1[:, :, 8])
        x_negated = embed(3, c // 16)(x1[:, :, 9])

        x_atk = fc_embed(c // 16, kernel_init=default_fc_init1)(num_transform(x2[:, :, 0:2]))
        x_def = fc_embed(c // 16, kernel_init=default_fc_init1)(num_transform(x2[:, :, 2:4]))
        x_type = fc_embed(c // 16 * 2, kernel_init=default_fc_init2)(x2[:, :, 4:].astype(self.dtype))

        x_id = jax.nn.swish(mlp((c,), kernel_init=default_fc_init2)(x_id.astype(self.dtype)))
        f_loc = embed(9, c // 16 * 2)(x_loc)
        f_seq = embed(76, c // 16 * 2)(x_seq)

        feats = [
            x_id, f_loc, f_seq, x_owner, x_position, x_overley, x_attribute,
            x_race, x_level, x_counter, x_negated, x_atk, x_def, x_type,
        ]
        if mask is not None:
            assert len(feats) == mask.shape[-1]
            feats = [
                jnp.where(mask[..., i : i + 1] == 1, f, f[..., -1:, :])
                for i, f in enumerate(feats)
            ]
        x_cards = jnp.concatenate(feats[1:], axis=-1)
        x_cards = mlp((c,), kernel_init=default_fc_init2)(x_cards)
        x_cards = x_cards * feats[0]
        f_cards = layer_norm()(x_cards)
        return f_cards, c_mask


class GlobalEncoderP2(nn.Module):
    channels: int = 128
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32
    version: int = 2

    @nn.compact
    def __call__(self, x):
        batch_size = x.shape[0]
        c = self.channels
        mlp = partial(MLP, dtype=self.dtype, param_dtype=self.param_dtype)
        layer_norm = partial(nn.LayerNorm, use_scale=True, use_bias=True, dtype=self.dtype)
        embed = partial(
            _embed_fp32_gather,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            embedding_init=default_embed_init,
        )
        fc_embed = partial(nn.Dense, use_bias=False, dtype=self.dtype, param_dtype=self.param_dtype)

        count_embed = embed(100, c // 16)
        hand_count_embed = embed(100, c // 16)

        num_fc = mlp((c // 8,), last_lin=False)
        bin_points, bin_intervals = make_bin_params(n_bins=32)
        num_transform = lambda v: num_fc(bytes_to_bin(v.astype(jnp.float32), bin_points, bin_intervals).astype(self.dtype))

        x1 = x[:, :4]
        x2 = x[:, 4:8].astype(jnp.int32)
        x3 = x[:, 8:22].astype(jnp.int32)

        x_lp = fc_embed(c // 4, kernel_init=default_fc_init2)(num_transform(x1[:, 0:2]))
        x_oppo_lp = fc_embed(c // 4, kernel_init=default_fc_init2)(num_transform(x1[:, 2:4]))

        x_turn = embed(20, c // 8)(x2[:, 0])
        x_phase = embed(11, c // 8)(x2[:, 1])
        x_if_first = embed(2, c // 8)(x2[:, 2])
        x_is_my_turn = embed(2, c // 8)(x2[:, 3])

        x_cs = count_embed(x3).reshape((batch_size, -1))
        x_my_hand_c = hand_count_embed(x3[:, 1])
        x_op_hand_c = hand_count_embed(x3[:, 8])

        out = jnp.concatenate(
            [x_lp, x_oppo_lp, x_turn, x_phase, x_if_first, x_is_my_turn, x_cs, x_my_hand_c, x_op_hand_c],
            axis=-1,
        )
        return layer_norm()(out)


class DynStateEncoderP2(nn.Module):
    """Zero-initialized residual encoder for O11 obs:dyn_ (chain stack, summons, locks, multi-select, coin + Phase B Imperm/Toggle)."""

    channels: int = 128
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32
    use_phase_b_dyn: bool = False
    use_phase_c_obs: bool = False

    @nn.compact
    def __call__(self, x_dyn: jnp.ndarray, card_lookup) -> jnp.ndarray:
        c = self.channels
        d = max(8, c // 16)
        embed = partial(
            _embed_fp32_gather,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            embedding_init=default_embed_init,
        )
        fc = partial(nn.Dense, dtype=self.dtype, param_dtype=self.param_dtype)
        xd = jnp.asarray(x_dyn, dtype=jnp.int32)

        f_chain_len = embed(16, d)(jnp.clip(xd[:, 0], 0, 15))
        f_chain_top = embed(3, d)(jnp.clip(xd[:, 1], 0, 2))
        f_chain_c1 = embed(3, d)(jnp.clip(xd[:, 2], 0, 2))
        f_chain_type = embed(5, d)(jnp.clip(xd[:, 3], 0, 4))
        f_chain_solv = embed(2, d)(jnp.clip(xd[:, 4], 0, 1))

        f_my_ns = embed(8, d)(jnp.clip(xd[:, 5], 0, 7))
        f_my_ex_ns = embed(2, d)(jnp.clip(xd[:, 6], 0, 1))
        f_op_ns = embed(8, d)(jnp.clip(xd[:, 7], 0, 7))
        f_my_nib = embed(16, d)(jnp.clip(xd[:, 8], 0, 15))
        f_op_nib = embed(16, d)(jnp.clip(xd[:, 9], 0, 15))

        rmask = xd[:, 10:11]
        bits = ((rmask >> jnp.arange(8, dtype=jnp.int32)[None, :]) & 1).astype(self.dtype or jnp.float32)
        f_locks = fc(max(16, c // 8))(bits)

        f_msg = embed(30, d)(jnp.clip(xd[:, 11], 0, 29))
        f_ms_min = embed(16, d)(jnp.clip(xd[:, 12], 0, 15))
        f_ms_max = embed(16, d)(jnp.clip(xd[:, 13], 0, 15))
        f_ms_idx = embed(16, d)(jnp.clip(xd[:, 14], 0, 15))
        f_coin_phase = embed(2, d)(jnp.clip(xd[:, 15], 0, 1))
        f_coin_won = embed(2, d)(jnp.clip(xd[:, 20], 0, 1))

        c_top_id = fc(max(16, c // 4))(card_lookup(decode_id(xd[:, 16:18])))
        c_prev_id = fc(max(16, c // 4))(card_lookup(decode_id(xd[:, 18:20])))

        cat = jnp.concatenate(
            [
                f_chain_len, f_chain_top, f_chain_c1, f_chain_type, f_chain_solv,
                f_my_ns, f_my_ex_ns, f_op_ns, f_my_nib, f_op_nib,
                f_locks, f_msg, f_ms_min, f_ms_max, f_ms_idx, f_coin_phase, f_coin_won,
                c_top_id, c_prev_id,
            ],
            axis=-1,
        )
        h = MLP((c,), last_lin=False, dtype=self.dtype, param_dtype=self.param_dtype)(cat)
        out = nn.Dense(
            c,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            kernel_init=nn.initializers.zeros,
            bias_init=nn.initializers.zeros,
            name="dyn_zero_proj",
        )(h)
        if self.use_phase_b_dyn and xd.shape[-1] >= 24:
            # Zero-initialized sibling residual branch for obs:dyn_[21..23] (Imperm columns, disabled zones, MD Toggle Reading)
            # Explicit module names preserve 100% parameter identity with pre-Phase-B 6L checkpoints!
            b21 = xd[:, 21:22]
            b22 = xd[:, 22:23]
            b23 = xd[:, 23:24]
            bits21 = ((b21 >> jnp.arange(8, dtype=jnp.int32)[None, :]) & 1).astype(self.dtype or jnp.float32)
            bits22 = ((b22 >> jnp.arange(8, dtype=jnp.int32)[None, :]) & 1).astype(self.dtype or jnp.float32)
            silent_bits = (((b23 >> 4) >> jnp.arange(4, dtype=jnp.int32)[None, :]) & 1).astype(self.dtype or jnp.float32)
            f_fcnt = _embed_fp32_gather(
                16, d, dtype=self.dtype, param_dtype=self.param_dtype,
                embedding_init=default_embed_init, name="pb_flash_cnt_embed",
            )(jnp.clip(b23[:, 0] & 0x0F, 0, 15))
            pb_in = jnp.concatenate([bits21, bits22, silent_bits, f_fcnt], axis=-1)
            pb_h = MLP(
                (max(64, c // 2),),
                last_lin=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="pb_mlp",
            )(pb_in)
            pb_res = nn.Dense(
                c,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                name="dyn_phase_b_zero_proj",
            )(pb_h)
            out = out + pb_res
        if self.use_phase_c_obs:
            # Zero-initialized sibling residual for obs:dyn_[24..47] (auto right-pads legacy 24B inputs to 48B)
            xd_c = jnp.pad(xd, ((0, 0), (0, max(0, 48 - xd.shape[-1])))) if xd.shape[-1] < 48 else xd
            dt = self.dtype or jnp.float32
            bits_of = lambda col: ((col[:, None] >> jnp.arange(8, dtype=jnp.int32)[None, :]) & 1).astype(dt)
            f_hint = _embed_fp32_gather(256, d, dtype=self.dtype, param_dtype=self.param_dtype, embedding_init=default_embed_init, name="pc_hint_emb")(jnp.clip(xd_c[:, 24], 0, 255))
            f_ceff = _embed_fp32_gather(16, max(4, d // 2), dtype=self.dtype, param_dtype=self.param_dtype, embedding_init=default_embed_init, name="pc_ceff_emb")(jnp.clip(xd_c[:, 25] & 0x0F, 0, 15))
            f_cflg = (((xd_c[:, 25:26] >> 4) >> jnp.arange(2, dtype=jnp.int32)[None, :]) & 1).astype(dt)
            f_c3 = nn.Dense(max(16, c // 4), dtype=self.dtype, param_dtype=self.param_dtype, name="pc_c3_fc")(card_lookup(decode_id(xd_c[:, 26:28])))
            f_atk_b = _embed_fp32_gather(24, max(4, d // 2), dtype=self.dtype, param_dtype=self.param_dtype, embedding_init=default_embed_init, name="pc_atkb_emb")(jnp.clip(xd_c[:, 28] & 0x7F, 0, 23))
            f_leth = ((xd_c[:, 28:29] >> 7) & 1).astype(dt)
            f_ast = _embed_fp32_gather(4, max(4, d // 2), dtype=self.dtype, param_dtype=self.param_dtype, embedding_init=default_embed_init, name="pc_ast_emb")(jnp.clip(xd_c[:, 29], 0, 3))
            f_ling = bits_of(xd_c[:, 30])
            f_lkid = nn.Dense(max(16, c // 4), dtype=self.dtype, param_dtype=self.param_dtype, name="pc_lk_fc")(card_lookup(decode_id(xd_c[:, 31:33])))
            f_edlk = bits_of(xd_c[:, 33])
            f_ssum = (xd_c[:, 34:35].astype(jnp.float32) / 255.0).astype(dt)
            f_mymz = _embed_fp32_gather(16, max(4, d // 2), dtype=self.dtype, param_dtype=self.param_dtype, embedding_init=default_embed_init, name="pc_mymz_emb")(jnp.clip(xd_c[:, 35], 0, 15))
            f_opmz = _embed_fp32_gather(16, max(4, d // 2), dtype=self.dtype, param_dtype=self.param_dtype, embedding_init=default_embed_init, name="pc_opmz_emb")(jnp.clip(xd_c[:, 36], 0, 15))
            pc_in = jnp.concatenate([f_hint, f_ceff, f_cflg, f_c3, f_atk_b, f_leth, f_ast, f_ling, f_lkid, f_edlk, f_ssum, f_mymz, f_opmz], axis=-1)
            pc_h = MLP((c,), last_lin=False, dtype=self.dtype, param_dtype=self.param_dtype, name="pc_dyn_mlp")(pc_in)
            out = out + nn.Dense(c, dtype=self.dtype, param_dtype=self.param_dtype, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros, name="dyn_phase_c_zero_proj")(pc_h)
        return out


class CardLookup(nn.Module):
    n_embed: int
    prior_dim: int
    adapter_dim: int = 32
    use_priors: bool = True
    freeze_id: bool = True
    adapter_drop_rate: float = 0.0
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, card_ids: jnp.ndarray, train: bool = False) -> jnp.ndarray:
        safe_ids = jnp.where((card_ids >= 0) & (card_ids < self.n_embed), card_ids, 0)
        id_embed = nn.Embed(
            self.n_embed,
            self.prior_dim,
            dtype=jnp.float32,
            param_dtype=self.param_dtype,
            embedding_init=default_embed_init,
            name="Embed_0",
        )
        x = id_embed(safe_ids)
        if self.dtype is not None:
            x = x.astype(self.dtype)
        if self.freeze_id:
            x = jax.lax.stop_gradient(x)
        if self.use_priors and self.adapter_dim > 0:
            adapter = nn.Embed(
                self.n_embed,
                self.adapter_dim,
                dtype=jnp.float32,
                param_dtype=self.param_dtype,
                embedding_init=nn.initializers.zeros,
                name="Adapter_0",
            )(safe_ids)
            if self.dtype is not None:
                adapter = adapter.astype(self.dtype)
            # Wave 4A: Unscaled per-token Adapter Dropout during training keeps frozen BGE text prior
            # live for unseen/rare cards while preserving EXACT 0.0 eval identity on warmstart!
            if train and self.adapter_drop_rate > 0.0 and self.has_rng("dropout"):
                keep_prob = float(max(0.0, min(1.0, 1.0 - self.adapter_drop_rate)))
                drop_key = self.make_rng("dropout")
                keep = jax.random.bernoulli(drop_key, keep_prob, shape=adapter.shape[:-1] + (1,))
                adapter = jnp.where(keep, adapter, jnp.zeros_like(adapter))
            x = jnp.concatenate([x, adapter], axis=-1)
        return x


class EncoderP2(nn.Module):
    channels: int = 128
    out_channels: Optional[int] = None
    num_layers: int = 2
    embedding_shape: Optional[Union[int, Tuple[int, int]]] = None
    use_priors: bool = True
    adapter_dim: int = 32
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32
    freeze_id: bool = True
    use_history: bool = True
    card_mask: bool = True
    noam: bool = True
    action_feats: bool = True
    info_mask: bool = False
    version: int = 2
    use_dyn_feats: bool = False
    use_phase_b_dyn: bool = False
    use_phase_c_obs: bool = False
    card_ext_drop_rate: float = 0.0
    use_action_field_xattn: bool = False
    head_dim: int = 128
    history_layers: int = 1
    use_history_actor_emb: bool = False
    history_actor_classes: int = 3
    use_action_local_rel: bool = False
    adapter_drop_rate: float = 0.0
    use_critic_opp_cond: bool = False
    card_tokens_128: bool = True
    return_turn_order_feat: bool = False

    @nn.compact
    def __call__(self, x, opp_cond: Optional[jnp.ndarray] = None, train: bool = False):
        c = self.channels
        if self.embedding_shape is None:
            n_embed, prior_dim = 999, 1024
        elif isinstance(self.embedding_shape, int):
            n_embed, prior_dim = self.embedding_shape, 1024
        else:
            n_embed, prior_dim = self.embedding_shape
        n_embed = 1 + n_embed  # index 0 for unknown / masked

        layer_norm = partial(nn.LayerNorm, use_scale=True, use_bias=True, dtype=self.dtype)
        embed = partial(
            _embed_fp32_gather,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            embedding_init=default_embed_init,
        )
        fc_layer = partial(nn.Dense, use_bias=False, param_dtype=self.param_dtype, dtype=self.dtype)

        card_lookup_mod = CardLookup(
            n_embed=n_embed,
            prior_dim=prior_dim,
            adapter_dim=self.adapter_dim if self.use_priors else 0,
            use_priors=self.use_priors,
            freeze_id=self.freeze_id,
            adapter_drop_rate=self.adapter_drop_rate,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            name="CardLookup",
        )
        card_lookup = lambda ids: card_lookup_mod(ids, train=train)
        card_encoder = CardEncoderP2(
            channels=c,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            version=self.version,
        )
        action_encoder = ActionEncoderV1(
            channels=c,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
        )

        x_cards = jnp.asarray(x["cards_"])
        x_global = jnp.asarray(x["global_"])
        x_actions = jnp.asarray(x["actions_"])
        x_h_actions = jnp.asarray(x["h_actions_"])
        mask = x.get("mask_", None) if self.info_mask else None
        if mask is not None:
            mask = jnp.asarray(mask)
        if self.info_mask and mask is not None:
            # Mathematical zero-leakage barrier before any card ID or stat lookup
            x_cards = mask_raw_cards(x_cards, mask)

        batch_size = x_global.shape[0]
        valid = x_global[:, -1] == 0

        x_id = card_lookup(decode_id(x_cards[:, :, :2].astype(jnp.int32)))
        f_cards, c_mask = card_encoder(x_id, x_cards[:, :, 2:], None)
        if self.use_phase_c_obs:
            # Zero-init 16B obs:card_ext_ residual (missing -> zeros; PTIE mask_raw_card_ext strictly enforced!)
            xe_raw = x.get("card_ext_", None)
            if xe_raw is None:
                xe = jnp.zeros((batch_size, x_cards.shape[1], 16), dtype=jnp.uint8)
            else:
                xe = jnp.asarray(xe_raw, dtype=jnp.uint8)
                if xe.shape[-1] < 16:
                    xe = jnp.pad(xe, ((0, 0), (0, 0), (0, 16 - xe.shape[-1])))
            if self.info_mask and mask is not None:
                xe = mask_raw_card_ext(xe, mask)
            xe_i = xe.astype(jnp.int32)
            dt = self.dtype or jnp.float32
            b8 = lambda col: ((col[..., None] >> jnp.arange(8, dtype=jnp.int32)) & 1).astype(dt)
            b_bits = jnp.concatenate([b8(xe_i[:, :, k]) for k in (0, 1, 2, 5, 6, 7, 8, 9, 10)], axis=-1)  # 72 bits
            ls = ((xe_i[:, :, 3] >> 4) & 0x0F).astype(jnp.float32) / 15.0
            rs = (xe_i[:, :, 3] & 0x0F).astype(jnp.float32) / 15.0
            atkd = ((xe_i[:, :, 4] >> 4) & 0x0F).astype(jnp.float32) / 15.0
            atkr = (xe_i[:, :, 4] & 0x0F).astype(jnp.float32) / 15.0
            ccnt = ((xe_i[:, :, 11] >> 4) & 0x0F).astype(jnp.float32) / 15.0
            icnt = (xe_i[:, :, 11] & 0x0F).astype(jnp.float32) / 15.0
            cidx = (xe_i[:, :, 14] & 0x0F).astype(jnp.float32) / 15.0
            cby = ((xe_i[:, :, 14] >> 4) & 1).astype(jnp.float32)
            scalars = jnp.stack([ls, rs, atkd, atkr, ccnt, icnt, cidx, cby], axis=-1).astype(dt)
            ecid = decode_id(xe_i[:, :, 12:14])
            f_ecid = jnp.where((ecid > 0)[..., None], nn.Dense(max(16, c // 8), dtype=self.dtype, param_dtype=self.param_dtype, name="pc_ecid_fc")(card_lookup(ecid)), jnp.zeros((batch_size, x_cards.shape[1], max(16, c // 8)), dtype=dt))
            ce_h = MLP((max(64, c // 2),), last_lin=False, dtype=self.dtype, param_dtype=self.param_dtype, name="pc_card_mlp")(jnp.concatenate([b_bits, scalars, f_ecid], axis=-1))
            ce_res = nn.Dense(c, dtype=self.dtype, param_dtype=self.param_dtype, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros, name="card_ext_zero_proj")(ce_h)
            if train and self.card_ext_drop_rate > 0.0 and self.has_rng("dropout"):
                kp = 1.0 - float(self.card_ext_drop_rate)
                keep_ce = jax.random.bernoulli(self.make_rng("dropout"), kp, shape=(batch_size, 1, 1))
                ce_res = jnp.where(keep_ce, ce_res, jnp.zeros_like(ce_res))
            f_cards = f_cards + jnp.where(c_mask[..., None], jnp.zeros_like(ce_res), ce_res)

        if self.card_tokens_128 and f_cards.shape[1] == 128:
            # Slot 127 is always empty (C++ max_cards*2-1=127); slicing yields 1+127=128 TPU MXU-aligned tokens
            f_cards = f_cards[:, :-1]
            c_mask = c_mask[:, :-1]

        # Card Transformer
        g_card_embed = self.param(
            "g_card_embed",
            lambda key, shape, dtype: jax.random.normal(key, shape, dtype) * 0.02,
            (1, c),
            self.param_dtype,
        )
        f_g_card = jnp.tile(g_card_embed, (batch_size, 1, 1)).astype(f_cards.dtype)
        f_cards = jnp.concatenate([f_g_card, f_cards], axis=1)
        if self.card_mask:
            c_mask = jnp.concatenate([jnp.zeros((batch_size, 1), dtype=c_mask.dtype), c_mask], axis=1)
        else:
            c_mask = None

        num_heads = max(2, c // max(1, self.head_dim))
        for _ in range(self.num_layers):
            f_cards = get_encoder_layer_cls(
                self.noam, num_heads, dtype=self.dtype, param_dtype=self.param_dtype
            )(f_cards, src_key_padding_mask=c_mask)
        f_cards = layer_norm()(f_cards)
        f_g_card = f_cards[:, 0]
        f_turn_order = None
        if self.return_turn_order_feat:
            f_cards_body = f_cards[:, 1:]
            valid_c = (~c_mask[:, 1:]) if c_mask is not None else jnp.ones(f_cards_body.shape[:2], dtype=jnp.bool_)
            v_f = valid_c.astype(jnp.float32)[..., None]
            mean_pool = (
                jnp.sum(f_cards_body.astype(jnp.float32) * v_f, axis=1)
                / jnp.maximum(jnp.sum(v_f, axis=1), 1.0)
            ).astype(f_cards.dtype)
            max_raw = jnp.max(
                jnp.where(valid_c[..., None], f_cards_body, jnp.asarray(-1e4, dtype=f_cards.dtype)),
                axis=1,
            )
            max_pool = jnp.where(
                jnp.any(valid_c, axis=1, keepdims=True),
                max_raw,
                jnp.zeros((batch_size, c), dtype=f_cards.dtype),
            )
            f_turn_order = jnp.concatenate([f_g_card, mean_pool, max_pool], axis=-1)

        # Global State
        x_global = GlobalEncoderP2(
            channels=c, dtype=self.dtype, param_dtype=self.param_dtype, version=self.version
        )(x_global)
        if self.version == 2:
            x_global = fc_layer(c)(x_global)
            f_global = x_global + GLUMlp(c * 2, dtype=self.dtype, param_dtype=self.param_dtype)(
                layer_norm()(x_global)
            )
        else:
            f_global = x_global + MLP((c * 2, c * 2), dtype=self.dtype, param_dtype=self.param_dtype)(x_global)
            f_global = fc_layer(c)(f_global)
        if self.use_dyn_feats and ("dyn_" in x) and (x["dyn_"] is not None):
            dyn_res = DynStateEncoderP2(
                channels=c, dtype=self.dtype, param_dtype=self.param_dtype,
                use_phase_b_dyn=self.use_phase_b_dyn,
                use_phase_c_obs=self.use_phase_c_obs,
            )(x["dyn_"], card_lookup)
            f_global = f_global + dyn_res
        if self.use_critic_opp_cond and opp_cond is not None:
            oc_h = MLP((c // 2,), last_lin=False, dtype=self.dtype, param_dtype=self.param_dtype)(
                jnp.asarray(opp_cond, dtype=self.dtype or jnp.float32)
            )
            oc_res = nn.Dense(
                c,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                name="opp_cond_zero_proj",
            )(oc_h)
            f_global = f_global + oc_res
        f_global = layer_norm()(f_global)

        # History Actions
        x_h_actions = x_h_actions.astype(jnp.int32)
        h_mask = (x_h_actions[:, :, 3] == 0).at[:, 0].set(False)
        x_h_id = fc_layer(c)(card_lookup(decode_id(x_h_actions[..., 1:3])))
        x_h_a_feats = action_encoder(x_h_actions[:, :, 3:12])
        x_h_a_turn = embed(20, c // 2)(x_h_actions[:, :, 12])
        x_h_a_phase = embed(12, c // 2)(x_h_actions[:, :, 13])
        x_h_a_feats.extend([x_h_id, x_h_a_turn, x_h_a_phase])
        x_h_a_feats = fc_layer(c)(layer_norm()(jnp.concatenate(x_h_a_feats, axis=-1)))
        if self.use_history_actor_emb:
            n_h_act = max(3, int(self.history_actor_classes))
            h_act_idx = x_h_actions[:, :, 0]
            if n_h_act <= 3:
                # Backward-compat remap for Wave 3 (3-class) checkpoints on Wave 4C engine:
                # 3/4 (me+opp_flash) -> 1 (me), 5 (opp+flash) -> 2 (opp) -> 0 distribution shift!
                h_act_idx = jnp.where((h_act_idx == 3) | (h_act_idx == 4), 1, jnp.where(h_act_idx == 5, 2, h_act_idx))
            h_actor_res = _embed_fp32_gather(
                n_h_act, c, dtype=self.dtype, param_dtype=self.param_dtype,
                embedding_init=nn.initializers.zeros, name="h_actor_embed",
            )(jnp.clip(h_act_idx, 0, n_h_act - 1))
            x_h_a_feats = x_h_a_feats + h_actor_res

        if self.noam:
            f_h_actions = x_h_a_feats
            for _ in range(self.history_layers):
                f_h_actions = LlamaEncoderLayer(
                    num_heads, dtype=self.dtype, param_dtype=self.param_dtype, rope=True,
                    n_positions=max(64, int(x_h_actions.shape[1])),
                )(f_h_actions, src_key_padding_mask=h_mask)
        else:
            f_h_actions = PositionalEncoding()(x_h_a_feats)
            for _ in range(self.history_layers):
                f_h_actions = EncoderLayer(num_heads, dtype=self.dtype, param_dtype=self.param_dtype)(
                    f_h_actions, src_key_padding_mask=h_mask
                )
        f_g_h_actions = layer_norm()(f_h_actions[:, 0])

        # Candidate Legal Actions
        x_actions = x_actions.astype(jnp.int32)
        na_card_embed = self.param(
            "na_card_embed",
            lambda key, shape, dtype: jax.random.normal(key, shape, dtype) * 0.02,
            (1, c),
            self.param_dtype,
        )
        f_na_card = jnp.tile(na_card_embed, (batch_size, 1, 1)).astype(f_cards.dtype)
        f_cards = jnp.concatenate([f_na_card, f_cards[:, 1:]], axis=1)

        spec_index = x_actions[..., 0]
        f_a_cards = f_cards[jnp.arange(batch_size)[:, None], spec_index]

        x_a_id = fc_layer(c)(card_lookup(decode_id(x_actions[..., 1:3])))
        x_a_feats = action_encoder(x_actions[..., 3:])
        x_a_feats.append(x_a_id)
        x_a_feats = fc_layer(c)(layer_norm()(jnp.concatenate(x_a_feats, axis=-1)))
        f_a_cards = fc_layer(c)(f_a_cards)
        f_actions = jax.nn.silu(f_a_cards) * x_a_feats
        f_actions = x_a_feats + fc_layer(c)(f_actions)

        if self.use_action_local_rel:
            # Wave 4A: Leak-free per-action local column/placement/chain relation injection (zero-init residual).
            # Uses ONLY public zone geometry (x_actions, public opp facedown S/T slots, public dyn_[21] Imperm mask).
            act_msg = x_actions[:, :, 3]
            act_verb = x_actions[:, :, 4]
            act_place = x_actions[:, :, 10]
            is_place_msg = (act_msg == 11) | (act_msg == 13)  # MSG_SELECT_PLACE / MSG_SELECT_DISFIELD
            is_own_mmz = is_place_msg & (act_place >= 1) & (act_place <= 5)
            is_own_emz = is_place_msg & ((act_place == 6) | (act_place == 7))
            is_own_st = is_place_msg & (act_place >= 8) & (act_place <= 12)
            # Map candidate place to observer's column 0..4 (-1 if not a column zone)
            act_col = jnp.where(
                is_own_mmz, act_place - 1,
                jnp.where(
                    is_own_st, act_place - 8,
                    jnp.where(act_place == 6, 1, jnp.where(act_place == 7, 3, -1)),
                ),
            )
            has_col = act_col >= 0
            safe_col = jnp.clip(act_col, 0, 4)

            # Public Imperm negated column mask from dyn_[21] bits 0..4
            if ("dyn_" in x) and (x["dyn_"] is not None) and (x["dyn_"].shape[-1] >= 22):
                imp_mask = jnp.asarray(x["dyn_"][:, 21], dtype=jnp.int32) & 0x1F
                is_imperm_col = has_col & (((imp_mask[:, None] >> safe_col) & 1) != 0)
            else:
                is_imperm_col = jnp.zeros_like(has_col)

            # Public opponent face-down S/T columns: ygopro.h encodes SZONE seq as 1-based (1..5; 6=Field)
            # Mirror mapping: opp seq=1 (their left) faces our col=4 (our right), opp seq=5 faces our col=0
            xc_i = x_cards.astype(jnp.int32)
            opp_fd_st = (
                (xc_i[:, :, 4] == 1)
                & (xc_i[:, :, 2] == 4)
                & ((xc_i[:, :, 5] == 2) | (xc_i[:, :, 5] == 6) | (xc_i[:, :, 5] == 7))
                & (xc_i[:, :, 3] >= 1)
                & (xc_i[:, :, 3] <= 5)
            )
            opp_col_idx = 5 - jnp.clip(xc_i[:, :, 3], 1, 5)  # (B, N_cards)
            opp_set_cols = jnp.any(
                opp_fd_st[:, :, None] & (opp_col_idx[:, :, None] == jnp.arange(5, dtype=jnp.int32)[None, None, :]),
                axis=1,
            )  # (B, 5)
            is_opp_set_col = has_col & jnp.take_along_axis(opp_set_cols, safe_col, axis=1)

            is_anima_col = is_own_mmz & ((act_col == 1) | (act_col == 3))
            is_act_place = (act_msg == 11) & (act_verb == 8)   # Wave 4C: Activate S/T placement
            is_set_place = (act_msg == 11) & (act_verb == 1)   # Wave 4C: Set S/T placement
            is_chain_cancel = (act_msg == 2) & (act_verb == 9)

            rel_feats = jnp.stack(
                [
                    is_own_st,
                    is_own_mmz,
                    is_own_emz,
                    is_imperm_col,
                    is_imperm_col & is_own_st,
                    is_imperm_col & is_own_mmz,
                    is_opp_set_col,
                    is_opp_set_col & is_own_st,
                    is_anima_col,
                    is_act_place,
                    is_set_place,
                    is_chain_cancel,
                ],
                axis=-1,
            ).astype(self.dtype or jnp.float32)
            rel_h = MLP(
                (max(32, c // 4),),
                last_lin=False,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                name="action_local_mlp",
            )(rel_feats)
            rel_res = nn.Dense(
                c,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                name="action_local_zero_proj",
            )(rel_h)
            f_actions = f_actions + rel_res

        a_mask = (x_actions[:, :, 3] == 0).at[:, 0].set(False)
        if self.use_action_field_xattn:
            # Zero-init lightweight f_actions -> on-field f_cards (MZone/SZone only) Cross-Attention
            f_c_body = f_cards[:, 1:]
            loc_body = x_cards[:, : f_c_body.shape[1], 2].astype(jnp.int32)
            fld_ok = (loc_body == 3) | (loc_body == 4)
            has_fld = jnp.any(fld_ok, axis=-1, keepdims=True)
            fld_safe = jnp.where(has_fld, fld_ok, fld_ok.at[:, 0].set(True))
            attn_m = fld_safe[:, None, None, :]
            af_out = nn.MultiHeadDotProductAttention(
                num_heads=max(2, c // 128), qkv_features=c, out_features=c,
                dtype=self.dtype, param_dtype=self.param_dtype, name="af_xattn",
            )(f_actions, f_c_body, mask=attn_m)
            af_res = nn.Dense(c, dtype=self.dtype, param_dtype=self.param_dtype, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros, name="af_xattn_zero_proj")(af_out)
            f_actions = f_actions + jnp.where(has_fld[:, :, None] & (~a_mask[:, :, None]), af_res, jnp.zeros_like(af_res))

        g_feats = [f_g_card, f_global]
        if self.use_history:
            g_feats.append(f_g_h_actions)
        if self.action_feats:
            f_actions_g = fc_layer(c)(f_actions)
            a_mask_ = 1.0 - a_mask.astype(f_actions.dtype)
            f_g_actions = (f_actions_g * a_mask_[:, :, None]).sum(axis=1)
            f_g_actions = f_g_actions / jnp.maximum(a_mask_.sum(axis=1, keepdims=True), 1.0)
            g_feats.append(f_g_actions)

        f_state = jnp.concatenate(g_feats, axis=-1)
        oc = self.out_channels or c
        if self.version == 2:
            f_state = GLUMlp(
                intermediate_size=c * 2,
                output_size=oc,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )(f_state)
        else:
            f_state = MLP((c * 2, oc), dtype=self.dtype, param_dtype=self.param_dtype)(f_state)
        f_state = layer_norm()(f_state)
        if self.return_turn_order_feat:
            return f_actions, f_state, a_mask, valid, f_turn_order
        return f_actions, f_state, a_mask, valid


class ActorP2(nn.Module):
    channels: int = 128
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, f_state, f_actions, mask):
        f_state = f_state.astype(self.dtype)
        f_actions = f_actions.astype(self.dtype)
        f_state = MLP(
            (self.channels,),
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            last_kernel_init=nn.initializers.orthogonal(0.01),
            use_bias=True,
        )(f_state)
        logits = jnp.einsum("bc,bnc->bn", f_state.astype(jnp.float32), f_actions.astype(jnp.float32))
        logits = jnp.where(mask, -1e9, logits)
        return logits


class FiLMActorP2(nn.Module):
    channels: int = 128
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32
    noam: bool = True

    @nn.compact
    def __call__(self, f_state, f_actions, mask):
        f_state = f_state.astype(self.dtype)
        f_actions = f_actions.astype(self.dtype)
        c = self.channels
        t = nn.Dense(c * 4, dtype=self.dtype, param_dtype=self.param_dtype)(f_state)
        a_s, a_b, o_s, o_b = jnp.split(t[:, None, :], 4, axis=-1)

        num_heads = max(2, c // 128)
        f_actions = get_encoder_layer_cls(
            self.noam, num_heads, dtype=self.dtype, param_dtype=self.param_dtype
        )(f_actions, mask, a_s, a_b, o_s, o_b)

        # Final policy projection in FP32, illegal actions masked to -1e9 for safe KL math
        logits = nn.Dense(
            1,
            dtype=jnp.float32,
            param_dtype=self.param_dtype,
            kernel_init=nn.initializers.orthogonal(0.01),
        )(f_actions)[:, :, 0]
        logits = jnp.where(mask, -1e9, logits)
        return logits


class BeliefHead(nn.Module):
    hidden_dim: int = 128
    num_threats: int = NUM_THREAT_CLASSES
    num_decks: int = NUM_DECK_CLASSES
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, f_state_r):
        h = nn.Dense(self.hidden_dim, dtype=self.dtype, param_dtype=self.param_dtype)(f_state_r)
        h = jax.nn.silu(h)
        threat_logits = nn.Dense(self.num_threats, dtype=jnp.float32, param_dtype=self.param_dtype)(h)
        deck_logits = nn.Dense(self.num_decks, dtype=jnp.float32, param_dtype=self.param_dtype)(h)
        return threat_logits, deck_logits


class CriticP2(nn.Module):
    channels: Sequence[int] = (256, 256, 256)
    out_dim: int = 51
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, f_state, train):
        f_state = f_state.astype(self.dtype)
        x = MLP(self.channels, last_lin=False, dtype=self.dtype, param_dtype=self.param_dtype)(f_state)
        return nn.Dense(
            self.out_dim,
            dtype=jnp.float32,
            param_dtype=self.param_dtype,
            kernel_init=nn.initializers.orthogonal(1.0),
        )(x)


class CrossCriticP2(nn.Module):
    channels: Sequence[int] = (256, 256, 256)
    out_dim: int = 51
    batch_norm_momentum: float = 0.99
    dtype: Optional[jnp.dtype] = None
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, f_state, train):
        x = f_state.astype(self.dtype)
        linear = partial(nn.Dense, dtype=self.dtype, param_dtype=self.param_dtype, use_bias=False)
        BN = partial(
            BatchRenorm,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            momentum=self.batch_norm_momentum,
            axis_name="local_devices",
            use_running_average=not train,
        )
        x = BN()(x)
        for ch in self.channels:
            x = linear(ch)(x)
            x = nn.relu(x)
            x = BN()(x)
        return nn.Dense(self.out_dim, dtype=jnp.float32, param_dtype=self.param_dtype)(x)


def rnn_step_by_main(rnn_layer, rstate, f_state, done, main):
    if main is not None:
        rstate1, rstate2 = rstate
        rstate = jax.tree.map(lambda x1, x2: jnp.where(main[:, None], x1, x2), rstate1, rstate2)
    rstate, f_state = rnn_layer(rstate, f_state)
    if main is not None:
        rstate1 = jax.tree.map(lambda x, y: jnp.where(main[:, None], x, y), rstate, rstate1)
        rstate2 = jax.tree.map(lambda x, y: jnp.where(main[:, None], y, x), rstate, rstate2)
        rstate = rstate1, rstate2
    if done is not None:
        rstate = jax.tree.map(lambda x: jnp.where(done[:, None], 0, x), rstate)
    return rstate, f_state


def rnn_forward_2p(rnn_layer, rstate, f_state, done, main):
    def body_fn(cell, carry, x, done, main):
        return rnn_step_by_main(cell, carry, x, done, main)

    scan = nn.scan(body_fn, variable_broadcast="params", split_rngs={"params": False})
    return scan(rnn_layer, rstate, f_state, done, main)


def rnn_step(rnn_layer, rstate, f_state, done):
    rstate, f_state = rnn_layer(rstate, f_state)
    if done is not None:
        rstate = jax.tree.map(lambda x: jnp.where(done[:, None], 0, x), rstate)
    return rstate, f_state


def rnn_forward(rnn_layer, rstate, f_state, done):
    def body_fn(cell, carry, x, done):
        return rnn_step(cell, carry, x, done)

    scan = nn.scan(body_fn, variable_broadcast="params", split_rngs={"params": False})
    return scan(rnn_layer, rstate, f_state, done)


@dataclass
class ModelArgsP2:
    num_layers: int = 2
    num_channels: int = 128
    use_history: bool = True
    card_mask: bool = True
    noam: bool = True
    action_feats: bool = True
    version: int = 2
    rnn_channels: int = 256
    rnn_type: Optional[Literal["lstm", "gru", "rwkv", "none"]] = "gru"
    film: bool = True
    rnn_shortcut: bool = False
    batch_norm: bool = False
    critic_width: int = 256
    critic_depth: int = 3
    rwkv_head_size: int = 32
    adapter_dim: int = 32
    hl_gauss_bins: int = 51
    use_belief: bool = True
    num_deck_classes: int = NUM_DECK_CLASSES
    num_threat_classes: int = NUM_THREAT_CLASSES
    use_dyn_feats: bool = False
    use_phase_b_dyn: bool = False
    use_phase_c_obs: bool = False
    card_ext_drop_rate: float = 0.0
    use_action_field_xattn: bool = False
    use_obs_value: bool = False
    head_dim: int = 128
    history_layers: int = 1
    use_raw_value_head: bool = False
    critic_num_layers: int = 0
    critic_rnn_type: str = ""
    use_critic_opp_cond: bool = False
    use_history_actor_emb: bool = False
    history_actor_classes: int = 3
    use_action_local_rel: bool = False
    use_state_skip_residual: bool = False
    use_belief_policy_feedback: bool = False
    adapter_drop_rate: float = 0.0
    card_tokens_128: bool = True
    stop_grad_obs_value: bool = False
    use_turn_order_head: bool = False
    use_q_head: bool = False


class RNNAgentP2(nn.Module):
    num_layers: int = 2
    num_channels: int = 128
    rnn_channels: int = 256
    use_history: bool = True
    card_mask: bool = True
    rnn_type: Optional[str] = "gru"
    film: bool = True
    noam: bool = True
    rwkv_head_size: int = 32
    action_feats: bool = True
    rnn_shortcut: bool = False
    batch_norm: bool = False
    critic_width: int = 256
    critic_depth: int = 3
    version: int = 2
    adapter_dim: int = 32
    hl_gauss_bins: int = 51
    use_belief: bool = True
    use_priors: bool = True
    num_deck_classes: int = NUM_DECK_CLASSES
    num_threat_classes: int = NUM_THREAT_CLASSES
    use_dyn_feats: bool = False
    use_phase_b_dyn: bool = False
    use_phase_c_obs: bool = False
    card_ext_drop_rate: float = 0.0
    use_action_field_xattn: bool = False
    use_obs_value: bool = False
    head_dim: int = 128
    history_layers: int = 1
    use_raw_value_head: bool = False
    critic_num_layers: int = 0
    critic_rnn_type: str = ""
    use_critic_opp_cond: bool = False
    use_history_actor_emb: bool = False
    history_actor_classes: int = 3
    use_action_local_rel: bool = False
    use_state_skip_residual: bool = False
    use_belief_policy_feedback: bool = False
    adapter_drop_rate: float = 0.0
    card_tokens_128: bool = True
    stop_grad_obs_value: bool = False
    use_turn_order_head: bool = False
    use_q_head: bool = False

    eval: bool = False
    actor: bool = True
    freeze_id: bool = True
    embedding_shape: Optional[Union[int, Tuple[int, int]]] = None
    dtype: jnp.dtype = jnp.bfloat16
    param_dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        x,
        rstate,
        done=None,
        switch_or_main=None,
        train=False,
        return_belief=False,
        return_obs_value=False,
        return_raw_value=False,
        return_q_values=False,
        opp_cond=None,
    ):
        batch_size = jax.tree.leaves(rstate)[0].shape[0]
        c = self.num_channels
        eff_rnn_type = self.critic_rnn_type if (not self.actor and self.critic_rnn_type) else self.rnn_type
        eff_num_layers = self.critic_num_layers if (not self.actor and self.critic_num_layers > 0) else self.num_layers
        oc = self.rnn_channels if eff_rnn_type == "rwkv" else None

        encoder = EncoderP2(
            channels=c,
            out_channels=oc,
            num_layers=eff_num_layers,
            embedding_shape=self.embedding_shape,
            use_priors=self.use_priors,
            adapter_dim=self.adapter_dim,
            dtype=self.dtype,
            param_dtype=self.param_dtype,
            freeze_id=self.freeze_id,
            use_history=self.use_history,
            card_mask=self.card_mask,
            noam=self.noam,
            action_feats=self.action_feats,
            info_mask=False if self.eval else bool(self.actor),
            version=self.version,
            use_dyn_feats=self.use_dyn_feats,
            use_phase_b_dyn=self.use_phase_b_dyn,
            use_phase_c_obs=self.use_phase_c_obs,
            card_ext_drop_rate=self.card_ext_drop_rate,
            use_action_field_xattn=self.use_action_field_xattn,
            head_dim=self.head_dim,
            history_layers=self.history_layers,
            use_history_actor_emb=self.use_history_actor_emb,
            history_actor_classes=self.history_actor_classes,
            use_action_local_rel=self.use_action_local_rel,
            adapter_drop_rate=self.adapter_drop_rate,
            use_critic_opp_cond=(not self.actor) and self.use_critic_opp_cond,
            card_tokens_128=self.card_tokens_128,
            return_turn_order_feat=bool(self.actor and self.use_turn_order_head),
        )
        if self.actor and self.use_turn_order_head:
            f_actions, f_state, mask, _valid, f_turn_order = encoder(x, opp_cond=opp_cond, train=train)
        else:
            f_actions, f_state, mask, _valid = encoder(x, opp_cond=opp_cond, train=train)
            f_turn_order = None

        if eff_rnn_type == "lstm":
            rnn_layer = nn.OptimizedLSTMCell(
                self.rnn_channels,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                kernel_init=nn.initializers.orthogonal(1.0),
            )
        elif eff_rnn_type == "gru":
            rnn_layer = nn.GRUCell(
                self.rnn_channels,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                kernel_init=nn.initializers.orthogonal(1.0),
            )
        elif eff_rnn_type == "rwkv":
            num_heads = self.rnn_channels // self.rwkv_head_size
            rnn_layer = Rwkv6SelfAttention(
                num_heads, dtype=self.dtype, param_dtype=self.param_dtype
            )
        else:
            rnn_layer = None

        if rnn_layer is None:
            f_state_r = f_state
        else:
            num_steps = f_state.shape[0] // batch_size
            multi_step = num_steps > 1
            if done is None:
                assert not multi_step
            if multi_step:
                f_state_r, done, switch_or_main = jax.tree.map(
                    lambda t: jnp.reshape(t, (num_steps, batch_size) + t.shape[1:]),
                    (f_state, done, switch_or_main),
                )
                if self.actor:
                    rstate, f_state_r = rnn_forward_2p(rnn_layer, rstate, f_state_r, done, switch_or_main)
                else:
                    rstate, f_state_r = rnn_forward(rnn_layer, rstate, f_state_r, done)
                f_state_r = f_state_r.reshape((-1, f_state_r.shape[-1]))
            else:
                if self.actor:
                    rstate, f_state_r = rnn_step_by_main(rnn_layer, rstate, f_state, done, switch_or_main)
                else:
                    rstate, f_state_r = rnn_step(rnn_layer, rstate, f_state, done)

        if self.use_state_skip_residual and rnn_layer is not None:
            # Wave 4A: Zero-initialized skip residual from Transformer f_state around GRU bottleneck
            f_state_r = f_state_r + nn.Dense(
                f_state_r.shape[-1],
                dtype=self.dtype,
                param_dtype=self.param_dtype,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                name="state_skip_zero_proj",
            )(f_state)

        if self.rnn_shortcut:
            f_state_r = jnp.concatenate([f_state, f_state_r], axis=-1)

        if self.actor:
            belief = None
            need_belief = self.use_belief and (return_belief or self.use_belief_policy_feedback)
            if need_belief:
                belief = BeliefHead(
                    num_threats=self.num_threat_classes,
                    num_decks=self.num_deck_classes,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                )(f_state_r)
            f_state_actor = f_state_r
            if self.use_belief_policy_feedback and belief is not None:
                # Wave 4A: Stop-gradient calibrated opponent belief vector injected into FiLM actor via zero-init residual
                th_p = jax.nn.sigmoid(belief[0].astype(jnp.float32))
                dk_p = jax.nn.softmax(belief[1].astype(jnp.float32), axis=-1)
                b_vec = jax.lax.stop_gradient(jnp.concatenate([th_p, dk_p], axis=-1)).astype(self.dtype or jnp.float32)
                b_h = MLP(
                    (max(64, c // 4),),
                    last_lin=False,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="belief_fb_mlp",
                )(b_vec)
                b_res = nn.Dense(
                    f_state_r.shape[-1],
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    kernel_init=nn.initializers.zeros,
                    bias_init=nn.initializers.zeros,
                    name="belief_fb_zero_proj",
                )(b_h)
                f_state_actor = f_state_r + b_res
            if self.film:
                head = FiLMActorP2(
                    channels=c, dtype=self.dtype, param_dtype=self.param_dtype, noam=self.noam
                )
            else:
                head = ActorP2(channels=c, dtype=self.dtype, param_dtype=self.param_dtype)
            logits = head(f_state_actor, f_actions, mask)
            if self.use_turn_order_head and f_turn_order is not None:
                # Dedicated zero-init residual TurnOrderHead (only active on Turn-0 MSG_SELECT_TURN_ORDER=28).
                # Uses post-mask, post-CardTransformer own main+extra deck summary -> mathematically zero-leak.
                to_h = MLP(
                    (max(64, c // 2),),
                    last_lin=False,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="TurnOrderHead_mlp",
                )(f_turn_order)
                to_delta = nn.Dense(
                    2,
                    dtype=jnp.float32,
                    param_dtype=self.param_dtype,
                    kernel_init=nn.initializers.zeros,
                    bias_init=nn.initializers.zeros,
                    name="TurnOrderHead_out",
                )(to_h)
                is_turn_order = jnp.asarray(x["actions_"][:, 0, 3], dtype=jnp.int32) == 28
                delta_pad = jnp.zeros_like(logits).at[:, :2].set(to_delta)
                logits = jnp.where(is_turn_order[:, None] & (~mask), logits + delta_pad, logits)
            if not return_belief:
                belief = None
            f_ov_in = jax.lax.stop_gradient(f_state_r) if self.stop_grad_obs_value else f_state_r
            obs_val = None
            if self.use_obs_value and return_obs_value:
                obs_val = CriticP2(
                    channels=(self.critic_width, self.critic_width),
                    out_dim=self.hl_gauss_bins,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="ObsValueHead",
                )(f_ov_in, train)
            obs_raw_val = None
            if self.use_raw_value_head and return_raw_value:
                obs_raw_val = CriticP2(
                    channels=(self.critic_width, self.critic_width),
                    out_dim=self.hl_gauss_bins,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="ObsRawValueHead",
                )(f_ov_in, train)
            if return_raw_value:
                return rstate, logits, belief, obs_val, obs_raw_val
            if return_obs_value:
                return rstate, logits, belief, obs_val
            if belief is not None:
                return rstate, logits, belief
            return rstate, logits
        else:
            CriticCls = CrossCriticP2 if self.batch_norm else CriticP2
            cs = [self.critic_width] * self.critic_depth
            critic = CriticCls(
                channels=cs,
                out_dim=self.hl_gauss_bins,
                dtype=self.dtype,
                param_dtype=self.param_dtype,
            )
            value_out = critic(f_state_r, train)
            q_adv = None
            if self.use_q_head and return_q_values:
                # Zero-init Dueling FiLM + Action-Self-Attention scalar Q-advantage head (VRPO / Q-Boosting).
                # Reuses already-computed [B, 96, d] f_actions with 51x less activation HBM than full 51-bin Q logits:
                #   Q(s, a) = stop_gradient(V(s)) + q_adv(s, a)
                # At init, q_adv(s, a) == 0.0 identically across all 96 slots -> zero policy/critic disruption!
                q_dim = 128
                f_act_n = nn.LayerNorm(dtype=self.dtype, param_dtype=self.param_dtype, name="CriticQ_ln_a")(f_actions)
                f_st_n = nn.LayerNorm(dtype=self.dtype, param_dtype=self.param_dtype, name="CriticQ_ln_s")(f_state_r)
                s_gate = nn.Dense(q_dim, dtype=self.dtype, param_dtype=self.param_dtype, name="CriticQ_sg")(f_st_n)
                s_bias = nn.Dense(q_dim, dtype=self.dtype, param_dtype=self.param_dtype, name="CriticQ_sb")(f_st_n)
                a_proj = nn.Dense(q_dim, dtype=self.dtype, param_dtype=self.param_dtype, name="CriticQ_a")(f_act_n)
                h_sa = jax.nn.silu(a_proj * (1.0 + s_gate[:, None, :]) + s_bias[:, None, :])
                attn_m = (~mask)[:, None, None, :]
                h_sa = h_sa + nn.MultiHeadDotProductAttention(
                    num_heads=4,
                    qkv_features=q_dim,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="CriticQ_attn",
                )(nn.LayerNorm(dtype=self.dtype, param_dtype=self.param_dtype, name="CriticQ_ln_h")(h_sa), mask=attn_m)
                q_adv = nn.Dense(
                    1,
                    dtype=jnp.float32,
                    param_dtype=self.param_dtype,
                    kernel_init=nn.initializers.zeros,
                    bias_init=nn.initializers.zeros,
                    name="CriticQ_out",
                )(h_sa)[..., 0]
                q_adv = jnp.where(mask, jnp.float32(0.0), q_adv)
            if self.use_raw_value_head and return_raw_value:
                raw_val_out = CriticCls(
                    channels=cs,
                    out_dim=self.hl_gauss_bins,
                    dtype=self.dtype,
                    param_dtype=self.param_dtype,
                    name="CriticRawValueHead",
                )(f_state_r, train)
                if q_adv is not None:
                    return rstate, value_out, raw_val_out, q_adv
                return rstate, value_out, raw_val_out
            if q_adv is not None:
                return rstate, value_out, q_adv
            return rstate, value_out

    def init_rnn_state(self, batch_size: int):
        np_dtype = np.float32
        eff_rnn_type = self.critic_rnn_type if (not self.actor and self.critic_rnn_type) else self.rnn_type
        if self.dtype in (jnp.bfloat16, jnp.float16):
            # Store JAX low-precision array directly when initialized on device
            z = lambda s: jnp.zeros(s, dtype=self.dtype)
        else:
            z = lambda s: np.zeros(s, dtype=np_dtype)
        if eff_rnn_type == "lstm":
            return (z((batch_size, self.rnn_channels)), z((batch_size, self.rnn_channels)))
        if eff_rnn_type == "gru":
            return z((batch_size, self.rnn_channels))
        if eff_rnn_type == "rwkv":
            head_size = self.rwkv_head_size
            num_heads = self.rnn_channels // self.rwkv_head_size
            return (z((batch_size, num_heads * head_size)), z((batch_size, num_heads * head_size * head_size)))
        return jnp.zeros((batch_size, 1), dtype=jnp.float32)


def _zero_init_encoder_layer_residuals(layer_dict: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
    """Zero out residual output projections of a newly added LlamaEncoderLayer / EncoderLayer so y = x + 0."""
    out = flax.core.unfreeze(layer_dict)
    zeroed = 0
    if isinstance(out.get("attn"), (dict, flax.core.FrozenDict)):
        attn = dict(out["attn"])
        if isinstance(attn.get("out"), (dict, flax.core.FrozenDict)):
            proj = dict(attn["out"])
            for k in ("kernel", "bias"):
                if k in proj and hasattr(proj[k], "shape"):
                    proj[k] = jnp.zeros_like(proj[k])
                    zeroed += 1
            attn["out"] = proj
        out["attn"] = attn
    if isinstance(out.get("mlp"), (dict, flax.core.FrozenDict)):
        mlp = dict(out["mlp"])
        for sub_k in ("down", "fc_2"):
            if isinstance(mlp.get(sub_k), (dict, flax.core.FrozenDict)):
                proj = dict(mlp[sub_k])
                for k in ("kernel", "bias"):
                    if k in proj and hasattr(proj[k], "shape"):
                        proj[k] = jnp.zeros_like(proj[k])
                        zeroed += 1
                mlp[sub_k] = proj
        out["mlp"] = mlp
    return out, zeroed


def warmstart_merge_params(
    target_vars: Dict[str, Any],
    source_vars: Dict[str, Any],
    *,
    tgt_card_layers: Optional[int] = None,
    tgt_history_layers: Optional[int] = None,
    src_card_layers: Optional[int] = None,
    src_history_layers: Optional[int] = None,
    zero_init_new_layers: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Copy matching-shape parameter leaves from `source_vars` into `target_vars`.

    Supports exact-identity Net2Deeper depth expansion in EncoderP2_0: when
    `tgt_card_layers` / `tgt_history_layers` exceed the source checkpoint's
    layer counts, existing history Transformer layers are shifted to their new
    Flax indices (preventing card/history weight collision!) and newly inserted
    layers have their residual output projections zero-initialized (`y = x + 0`).
    """
    stats = {
        "copied": 0,
        "partial_copied": 0,
        "skipped": 0,
        "remapped_history_layers": 0,
        "new_zero_init_layers": 0,
        "zeroed_leaves": 0,
    }

    tgt_u = flax.core.unfreeze(target_vars)
    src_u = flax.core.unfreeze(source_vars)
    new_layer_keys = set()

    # Handle Flax sequential auto-naming collision between Card & History Transformer layers
    tgt_enc = tgt_u.get("params", {}).get("EncoderP2_0") if isinstance(tgt_u, dict) else None
    src_enc = src_u.get("params", {}).get("EncoderP2_0") if isinstance(src_u, dict) else None
    if (
        isinstance(tgt_enc, dict)
        and isinstance(src_enc, dict)
        and tgt_card_layers is not None
        and tgt_history_layers is not None
    ):
        for pfx in ("LlamaEncoderLayer_", "EncoderLayer_"):
            tgt_idxs = sorted(int(k[len(pfx):]) for k in tgt_enc if k.startswith(pfx) and k[len(pfx):].isdigit())
            src_idxs = sorted(int(k[len(pfx):]) for k in src_enc if k.startswith(pfx) and k[len(pfx):].isdigit())
            if not tgt_idxs or not src_idxs:
                continue
            tgt_total = len(tgt_idxs)
            src_total = len(src_idxs)
            if tgt_total == tgt_card_layers + tgt_history_layers and tgt_total > src_total:
                s_hist = int(src_history_layers) if src_history_layers is not None else int(tgt_history_layers)
                s_card = int(src_card_layers) if src_card_layers is not None else (src_total - s_hist)
                if (
                    s_card >= 0
                    and s_hist >= 0
                    and (s_card + s_hist) == src_total
                    and tgt_card_layers >= s_card
                    and tgt_history_layers >= s_hist
                ):
                    src_enc_new = {k: v for k, v in src_enc.items() if not (k.startswith(pfx) and k[len(pfx):].isdigit())}
                    for i in range(s_card):
                        src_enc_new[f"{pfx}{i}"] = src_enc[f"{pfx}{i}"]
                    for i in range(s_card, tgt_card_layers):
                        new_layer_keys.add(f"{pfx}{i}")
                    for j in range(s_hist):
                        src_enc_new[f"{pfx}{tgt_card_layers + j}"] = src_enc[f"{pfx}{s_card + j}"]
                        if (tgt_card_layers + j) != (s_card + j):
                            stats["remapped_history_layers"] += 1
                    for j in range(s_hist, tgt_history_layers):
                        new_layer_keys.add(f"{pfx}{tgt_card_layers + j}")
                    src_u = dict(src_u)
                    src_u["params"] = dict(src_u["params"])
                    src_u["params"]["EncoderP2_0"] = src_enc_new
                break

    def _merge(tgt, src, path=()):
        if isinstance(tgt, (dict, flax.core.FrozenDict)) and isinstance(src, (dict, flax.core.FrozenDict)):
            out = {}
            for k, tv in tgt.items():
                if k in src:
                    out[k] = _merge(tv, src[k], path + (str(k),))
                else:
                    def _count_leaves(node):
                        return len(jax.tree.leaves(node))
                    stats["skipped"] += _count_leaves(tv)
                    out[k] = tv
            return out
        if hasattr(tgt, "shape") and hasattr(src, "shape"):
            ts, ss = tuple(tgt.shape), tuple(src.shape)
            if ts == ss:
                stats["copied"] += 1
                return jnp.asarray(src, dtype=tgt.dtype)
            # Wave 4A zero-loss partial-slice warmstart:
            # 1) h_actor_embed: (3, C) -> (6, C), copying [:3] and zero-initializing [3:]
            if len(path) >= 2 and path[-2] == "h_actor_embed" and path[-1] == "embedding":
                if len(ts) == 2 and len(ss) == 2 and ts[1] == ss[1] and ts[0] > ss[0]:
                    arr = jnp.zeros(ts, dtype=tgt.dtype).at[: ss[0], :].set(jnp.asarray(src, dtype=tgt.dtype))
                    stats["partial_copied"] += 1
                    return arr
            # 2) BeliefHead threat output Dense_1: V2 (22) -> V3 (30) preserving 0..19 staples + trailing 2 summary classes!
            if len(path) >= 3 and path[-3] == "BeliefHead_0" and path[-2] == "Dense_1":
                src_a = jnp.asarray(src, dtype=tgt.dtype)
                if path[-1] == "kernel" and len(ts) == 2 and len(ss) == 2 and ts[0] == ss[0] and ts[1] > ss[1] and ss[1] >= 4:
                    n_base = ss[1] - 2
                    arr = jnp.asarray(tgt, dtype=tgt.dtype)
                    arr = arr.at[:, :n_base].set(src_a[:, :n_base])
                    arr = arr.at[:, -2:].set(src_a[:, -2:])
                    stats["partial_copied"] += 1
                    return arr
                if path[-1] == "bias" and len(ts) == 1 and len(ss) == 1 and ts[0] > ss[0] and ss[0] >= 4:
                    n_base = ss[0] - 2
                    arr = jnp.asarray(tgt, dtype=tgt.dtype)
                    arr = arr.at[:n_base].set(src_a[:n_base])
                    arr = arr.at[-2:].set(src_a[-2:])
                    stats["partial_copied"] += 1
                    return arr
        stats["skipped"] += 1
        return tgt

    merged = _merge(tgt_u, src_u, ())
    if zero_init_new_layers and new_layer_keys:
        enc_m = merged.get("params", {}).get("EncoderP2_0")
        if isinstance(enc_m, dict):
            for lk in sorted(new_layer_keys):
                if lk in enc_m and isinstance(enc_m[lk], (dict, flax.core.FrozenDict)):
                    enc_m[lk], nz = _zero_init_encoder_layer_residuals(enc_m[lk])
                    stats["new_zero_init_layers"] += 1
                    stats["zeroed_leaves"] += nz
    return merged, stats
