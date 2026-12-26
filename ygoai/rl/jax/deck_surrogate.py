"""Deep Surrogate-Assisted MAP-Elites (DSA-ME) Set Transformer Pairwise Win-Rate Predictor."""
from typing import Dict, List, Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

MAX_UNIQUE_SLOTS = 64


def encode_deck_tokens(
    deck_cards: List[int],
    code_to_id: Dict[int, int],
    priors: np.ndarray,
    max_slots: int = MAX_UNIQUE_SLOTS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode multiset deck into unique (slot_emb[S, 256], counts[S], mask[S]) + deck_size scalar."""
    from collections import Counter

    c = Counter(deck_cards)
    items = sorted(c.items(), key=lambda x: x[0])[:max_slots]
    D = priors.shape[1]
    emb = np.zeros((max_slots, D), dtype=np.float32)
    cnts = np.zeros((max_slots,), dtype=np.float32)
    mask = np.zeros((max_slots,), dtype=np.float32)
    for idx, (code, count) in enumerate(items):
        cid = code_to_id.get(code, 0)
        if 0 <= cid < priors.shape[0]:
            emb[idx] = priors[cid]
        cnts[idx] = float(min(count, 3)) / 3.0
        mask[idx] = 1.0
    return emb, cnts, mask


class SetDeckEncoder(nn.Module):
    d_model: int = 128
    num_heads: int = 4
    num_seeds: int = 2

    @nn.compact
    def __call__(self, emb: jnp.ndarray, cnts: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        # emb: (B, S, 256), cnts: (B, S), mask: (B, S)
        x = jnp.concatenate([emb, cnts[..., None]], axis=-1)
        h = nn.Dense(self.d_model)(x)
        h = nn.LayerNorm()(h)
        h = nn.gelu(h)

        # Self-attention over unique card slots in deck
        attn_mask = (mask[:, None, None, :] > 0.5) & (mask[:, None, :, None] > 0.5)
        h_att = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.d_model,
            out_features=self.d_model,
        )(h, h, mask=attn_mask)
        h = nn.LayerNorm()(h + h_att)
        ff = nn.Dense(self.d_model * 2)(h)
        ff = nn.gelu(ff)
        ff = nn.Dense(self.d_model)(ff)
        h = nn.LayerNorm()(h + ff)

        # PMA pooling (seed attention + masked mean pooling)
        B = h.shape[0]
        seeds = self.param("pma_seeds", nn.initializers.normal(0.02), (1, self.num_seeds, self.d_model))
        q = jnp.broadcast_to(seeds, (B, self.num_seeds, self.d_model))
        pma_mask = mask[:, None, None, :] > 0.5
        pma = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.d_model,
            out_features=self.d_model,
        )(q, h, mask=pma_mask)
        pma_flat = pma.reshape((B, self.num_seeds * self.d_model))

        m_exp = mask[..., None]
        mean_pool = jnp.sum(h * m_exp, axis=1) / jnp.maximum(jnp.sum(m_exp, axis=1), 1.0)
        deck_size = jnp.sum(cnts * 3.0 * mask, axis=-1, keepdims=True) / 60.0
        out = jnp.concatenate([pma_flat, mean_pool, deck_size], axis=-1)
        out = nn.Dense(self.d_model)(out)
        out = nn.LayerNorm()(out)
        out = nn.gelu(out)
        return out


class PairwiseDeckSurrogate(nn.Module):
    d_model: int = 128

    @nn.compact
    def __call__(self, emb1, cnt1, m1, emb2, cnt2, m2):
        enc = SetDeckEncoder(d_model=self.d_model, name="deck_enc")
        z1 = enc(emb1, cnt1, m1)
        z2 = enc(emb2, cnt2, m2)

        fc1 = nn.Dense(self.d_model, name="head_fc1")
        fc2 = nn.Dense(self.d_model // 2, name="head_fc2")
        out_proj = nn.Dense(1, name="head_out")

        def score_pair(a, b):
            feat = jnp.concatenate([a, b, a - b, a * b], axis=-1)
            h = nn.gelu(fc1(feat))
            h = nn.gelu(fc2(h))
            return out_proj(h).squeeze(-1)

        # Antisymmetric logit: W(d1, d2) = sigmoid((s(d1, d2) - s(d2, d1)) / 2)
        s12 = score_pair(z1, z2)
        s21 = score_pair(z2, z1)
        logit = 0.5 * (s12 - s21)
        return jax.nn.sigmoid(logit), logit


def train_surrogate_ensemble(
    X_pairs: List[Tuple[int, int]],
    y_wrs: np.ndarray,
    deck_encodings: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_models: int = 3,
    epochs: int = 120,
    lr: float = 1e-3,
    seed: int = 42,
):
    """Train ensemble of Set Transformer pairwise win-rate surrogates."""
    emb_arr = np.stack([deck_encodings[i][0] for i in range(len(deck_encodings))], axis=0)
    cnt_arr = np.stack([deck_encodings[i][1] for i in range(len(deck_encodings))], axis=0)
    msk_arr = np.stack([deck_encodings[i][2] for i in range(len(deck_encodings))], axis=0)

    idx1 = np.array([p[0] for p in X_pairs], dtype=np.int32)
    idx2 = np.array([p[1] for p in X_pairs], dtype=np.int32)
    targets = np.asarray(y_wrs, dtype=np.float32)

    e1_j = jax.device_put(jnp.asarray(emb_arr[idx1]))
    c1_j = jax.device_put(jnp.asarray(cnt_arr[idx1]))
    m1_j = jax.device_put(jnp.asarray(msk_arr[idx1]))
    e2_j = jax.device_put(jnp.asarray(emb_arr[idx2]))
    c2_j = jax.device_put(jnp.asarray(cnt_arr[idx2]))
    m2_j = jax.device_put(jnp.asarray(msk_arr[idx2]))
    y_j = jax.device_put(jnp.asarray(targets))

    model = PairwiseDeckSurrogate(d_model=128)
    tx = optax.adamw(learning_rate=lr, weight_decay=1e-4)

    def loss_fn(params, e1, c1, m1, e2, c2, m2, y):
        pred, logit = model.apply(params, e1, c1, m1, e2, c2, m2)
        bce = optax.sigmoid_binary_cross_entropy(logit, y)
        mse = (pred - y) ** 2
        return jnp.mean(bce + 2.0 * mse)

    @jax.jit
    def step_fn(params, opt_state, e1, c1, m1, e2, c2, m2, y):
        loss, grads = jax.value_and_grad(loss_fn)(params, e1, c1, m1, e2, c2, m2, y)
        updates, opt_state = tx.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    params_list = []
    final_losses = []
    N = len(X_pairs)
    batch_sz = min(128, N)
    rng = np.random.default_rng(seed)
    for k in range(n_models):
        key = jax.random.PRNGKey(seed + k * 101)
        params = model.init(key, e1_j[:2], c1_j[:2], m1_j[:2], e2_j[:2], c2_j[:2], m2_j[:2])
        opt_state = tx.init(params)
        last_l = 0.0
        for ep in range(epochs):
            perm = rng.permutation(N)
            for s in range(0, N, batch_sz):
                b = perm[s : s + batch_sz]
                params, opt_state, l = step_fn(
                    params, opt_state, e1_j[b], c1_j[b], m1_j[b], e2_j[b], c2_j[b], m2_j[b], y_j[b]
                )
                last_l = float(l)
        params_list.append(params)
        final_losses.append(last_l)

    @jax.jit
    def _predict_single(params, e1, c1, m1, e2, c2, m2):
        pred, _ = model.apply(params, e1, c1, m1, e2, c2, m2)
        return pred

    def predict_ucb(cand_encs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], opp_encs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], opp_weights: np.ndarray, beta: float = 0.5):
        """Return (mean_wr, std_wr, ucb_wr) for each candidate against weighted meta opponents."""
        C = len(cand_encs)
        O = len(opp_encs)
        ce = jnp.asarray(np.stack([x[0] for x in cand_encs], axis=0))
        cc = jnp.asarray(np.stack([x[1] for x in cand_encs], axis=0))
        cm = jnp.asarray(np.stack([x[2] for x in cand_encs], axis=0))
        oe = jnp.asarray(np.stack([x[0] for x in opp_encs], axis=0))
        oc = jnp.asarray(np.stack([x[1] for x in opp_encs], axis=0))
        om = jnp.asarray(np.stack([x[2] for x in opp_encs], axis=0))

        # Tile (C * O)
        e1 = jnp.repeat(ce, O, axis=0)
        c1 = jnp.repeat(cc, O, axis=0)
        m1 = jnp.repeat(cm, O, axis=0)
        e2 = jnp.tile(oe, (C, 1, 1))
        c2 = jnp.tile(oc, (C, 1))
        m2 = jnp.tile(om, (C, 1))

        preds = []
        w = np.asarray(opp_weights, dtype=np.float32)
        w = w / np.sum(w)
        for p in params_list:
            pr = np.asarray(_predict_single(p, e1, c1, m1, e2, c2, m2)).reshape(C, O)
            preds.append(pr @ w)
        preds_arr = np.stack(preds, axis=0)  # (K, C)
        mu = np.mean(preds_arr, axis=0)
        sd = np.std(preds_arr, axis=0)
        return mu, sd, mu + beta * sd

    return {
        "params_list": params_list,
        "final_losses": final_losses,
        "predict_ucb": predict_ucb,
        "predict_pair": lambda params, e1, c1, m1, e2, c2, m2: np.asarray(_predict_single(params, e1, c1, m1, e2, c2, m2)),
    }

