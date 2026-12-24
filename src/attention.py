"""Causal-Safe Repeated-Span Relative Attention Arbitrator for Qwen3-VL-2B.

Key architectural guarantees (per HARI-AAG Round 7 & Round 8 spec):
1. Attention is ONLY used lazily as a tie-breaker among verified Florence-2 boxes —
   it NEVER proposes boxes and NEVER vetoes ultra-small objects.
2. Uses a causal-safe repeated-span prompt (`{Q}\\nFocus target: {referring_span}`) so
   every query token in the repeated span has full causal visibility of the entire question
   while avoiding answer-token semantic bias.
3. Exact low-VRAM hook on target decoder layers (`q_proj`, `k_proj`, optional `q_norm`/`k_norm`,
   exact Interleaved M-RoPE `(cos, sin)`, GQA `repeat_kv`, causal mask, full-sequence softmax
   ONLY for the span query rows -> < 15 MB extra VRAM, works even under Flash/SDPA).
4. Relative attention normalizes against a generic prompt (`A_rel = A_Q / (A_generic + eps)`)
   to suppress attention sinks.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from .prompts import causal_safe_attention_prompt
from .utils import fit_budget


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings supporting both (B, L, D) and (B, 1, L, D) cos/sin."""
    if cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        bsz, num_kv_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(bsz, num_kv_heads * n_rep, slen, head_dim)


def get_decoder_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    """Locate the LLM decoder layer list across Qwen3-VL, Qwen2.5-VL, and Qwen2-VL layouts."""
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, (torch.nn.ModuleList, list)) and len(cur) > 0:
            return cur
    raise AttributeError(
        "Could not locate decoder layers on VLM model. Inspect model architecture."
    )


def get_image_token_id(vlm: Any) -> int:
    cfg = getattr(vlm.model, "config", None)
    for attr in ("image_token_id", "vision_token_id"):
        val = getattr(cfg, attr, None)
        if val is not None:
            return int(val)
    proc_id = getattr(vlm.processor, "image_token_id", None)
    if proc_id is not None:
        return int(proc_id)
    tk = vlm.processor.tokenizer
    for tok_str in ("<|image_pad|>", "<image>"):
        tid = tk.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            return tid
    raise ValueError("Unable to resolve image_token_id for VLM.")


def find_subsequence_last(seq: Sequence[int], sub: Sequence[int]) -> List[int]:
    """Find token indices of the LAST occurrence of `sub` inside `seq`."""
    n, m = len(seq), len(sub)
    if m == 0 or m > n:
        return []
    for start in range(n - m, -1, -1):
        if list(seq[start : start + m]) == list(sub):
            return list(range(start, start + m))
    return []


def compute_query_rows_attention(
    attn_module: torch.nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
    query_indices: Sequence[int],
    vis_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute exact full-row softmax attention from `query_indices` to visual tokens.

    Runs strictly in FP32 for numerical stability and allocates only (B, H_q, |Q|, L) memory.
    Handles Qwen3-VL's `q_norm` / `k_norm`, Interleaved M-RoPE `(cos, sin)`, and GQA.

    Returns:
        1D FP32 tensor of shape (num_visual_tokens,) averaged over heads and query_indices.
    """
    bsz, seq_len, _ = hidden_states.shape
    head_dim = getattr(attn_module, "head_dim", None)
    if head_dim is None:
        num_heads = int(attn_module.num_heads)
        head_dim = hidden_states.shape[-1] // num_heads
    else:
        head_dim = int(head_dim)

    q = attn_module.q_proj(hidden_states)
    k = attn_module.k_proj(hidden_states)

    num_q_heads = q.shape[-1] // head_dim
    num_kv_heads = k.shape[-1] // head_dim
    num_kv_groups = max(1, num_q_heads // num_kv_heads)

    q = q.view(bsz, seq_len, num_q_heads, head_dim)
    k = k.view(bsz, seq_len, num_kv_heads, head_dim)

    # Qwen3 / Qwen3-VL applies per-head RMSNorm to Q and K before RoPE
    if hasattr(attn_module, "q_norm") and attn_module.q_norm is not None:
        q = attn_module.q_norm(q)
    if hasattr(attn_module, "k_norm") and attn_module.k_norm is not None:
        k = attn_module.k_norm(k)

    q = q.transpose(1, 2)  # (B, H_q, L, D)
    k = k.transpose(1, 2)  # (B, H_kv, L, D)

    if position_embeddings is not None:
        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb(q, k, cos.to(q.dtype), sin.to(k.dtype))

    k = _repeat_kv(k, num_kv_groups)  # (B, H_q, L, D)

    q_idx = torch.as_tensor(query_indices, dtype=torch.long, device=q.device)
    q_sub = q[:, :, q_idx, :].float()  # (B, H_q, |Q|, D)
    k_fp32 = k.float()  # (B, H_q, L, D)

    scaling = float(getattr(attn_module, "scaling", 1.0 / math.sqrt(head_dim)))
    scores = torch.matmul(q_sub, k_fp32.transpose(-2, -1)) * scaling  # (B, H_q, |Q|, L)

    # Exact causal mask: key index j > query index i is masked to -inf
    key_pos = torch.arange(seq_len, device=q.device).unsqueeze(0)  # (1, L)
    causal_block = key_pos > q_idx.unsqueeze(1)  # (|Q|, L)
    scores = scores.masked_fill(causal_block.unsqueeze(0).unsqueeze(0), float("-inf"))

    # Exact full-sequence softmax per head
    probs = torch.softmax(scores, dim=-1)  # (B, H_q, |Q|, L)
    vis_probs = probs[0, :, :, vis_mask]  # (H_q, |Q|, N_vis)
    return vis_probs.mean(dim=(0, 1)).detach().cpu()  # (N_vis,)


class RelativeAttentionArbitrator:
    """Extracts causal-safe repeated-span relative attention maps from Qwen3-VL-2B."""

    def __init__(
        self,
        vlm: Any,
        layers: Sequence[int] = (16, 18, 20),
        global_low_pixels: int = 512 * 1024,
        eps: float = 1e-6,
        box_pad_cells: int = 1,
        generic_prompt: str = "Describe this image in general.",
    ) -> None:
        self.vlm = vlm
        self.decoder_layers = get_decoder_layers(vlm.model)
        n_layers = len(self.decoder_layers)
        self.layers = [l for l in layers if 0 <= l < n_layers]
        if not self.layers:
            mid = n_layers // 2
            self.layers = [mid, min(n_layers - 1, mid + 2)]
        self.image_token_id = get_image_token_id(vlm)
        self.global_low_pixels = global_low_pixels
        self.eps = eps
        self.box_pad_cells = box_pad_cells
        self.generic_prompt = generic_prompt
        self._generic_cache_key: Optional[int] = None
        self._generic_cache_map: Optional[np.ndarray] = None

    @torch.no_grad()
    def _extract_attention_grid(
        self,
        low_img: Image.Image,
        prompt: str,
        target_suffix: Optional[str] = None,
        layers: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Run 1 forward pass with lightweight hooks on selected layers and return 2D grid (Hg, Wg)."""
        use_layers = list(layers) if layers is not None else self.layers
        inputs, _ = self.vlm._build_inputs(
            [("img", low_img), ("text", prompt)], add_generation_prompt=False
        )
        input_ids = inputs["input_ids"][0]
        vis_mask = input_ids == self.image_token_id

        grid_thw = inputs["image_grid_thw"][0].tolist()
        merge = self.vlm.merge_size
        grid_h = int(grid_thw[1]) // merge
        grid_w = int(grid_thw[2]) // merge

        # Locate query token indices for the repeated referring span (or last user tokens for generic)
        query_indices: List[int] = []
        if target_suffix:
            tk = self.vlm.processor.tokenizer
            sub_ids = tk.encode(target_suffix, add_special_tokens=False)
            seq_list = input_ids.tolist()
            query_indices = find_subsequence_last(seq_list, sub_ids)
            if not query_indices:
                # Fallback: try with leading space (BPE tokenizers like Qwen)
                sub_ids_sp = tk.encode(" " + target_suffix, add_special_tokens=False)
                query_indices = find_subsequence_last(seq_list, sub_ids_sp)
        if not query_indices:
            # Fallback to the final non-special user content tokens before assistant turn
            seq_len = int(input_ids.shape[0])
            query_indices = list(range(max(0, seq_len - 4), seq_len))

        collected: Dict[int, torch.Tensor] = {}
        handles = []

        def _make_hook(layer_id: int):
            def _hook(module: torch.nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
                hidden_states = kwargs.get("hidden_states", args[0] if len(args) > 0 else None)
                pos_emb = kwargs.get("position_embeddings", None)
                if pos_emb is None and len(args) > 1:
                    for a in args[1:]:
                        if isinstance(a, tuple) and len(a) == 2 and torch.is_tensor(a[0]):
                            pos_emb = a
                            break
                if hidden_states is not None:
                    collected[layer_id] = compute_query_rows_attention(
                        module, hidden_states, pos_emb, query_indices, vis_mask
                    )

            return _hook

        for lid in use_layers:
            attn_mod = self.decoder_layers[lid].self_attn
            handles.append(attn_mod.register_forward_pre_hook(_make_hook(lid), with_kwargs=True))

        try:
            self.vlm.model(**inputs, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        if not collected:
            raise RuntimeError("Attention pre-hook did not capture any layer activations.")

        stacked = torch.stack(list(collected.values()), dim=0).mean(dim=0).numpy()
        if stacked.size != grid_h * grid_w:
            # Guard against unexpected token count mismatch
            side = int(round(math.sqrt(stacked.size)))
            return stacked[: side * side].reshape(side, side)
        return stacked.reshape(grid_h, grid_w)

    def compute_relative_attention_map(
        self,
        img: Image.Image,
        question: str,
        referring_span: str,
        layers: Optional[Sequence[int]] = None,
        cache_generic_for_id: Optional[int] = None,
    ) -> np.ndarray:
        """Compute sink-suppressed relative attention map A_rel = A_Q / (A_generic + eps)."""
        low_img = fit_budget(img, self.global_low_pixels)
        q_prompt, suffix = causal_safe_attention_prompt(question, referring_span)
        a_q = self._extract_attention_grid(low_img, q_prompt, target_suffix=suffix, layers=layers)

        if (
            cache_generic_for_id is not None
            and self._generic_cache_key == cache_generic_for_id
            and self._generic_cache_map is not None
            and layers is None
        ):
            a_gen = self._generic_cache_map
        else:
            a_gen = self._extract_attention_grid(
                low_img, self.generic_prompt, target_suffix=None, layers=layers
            )
            if cache_generic_for_id is not None and layers is None:
                self._generic_cache_key = cache_generic_for_id
                self._generic_cache_map = a_gen

        a_rel = a_q / (a_gen + self.eps)
        total = float(a_rel.sum())
        if total > 0:
            a_rel = a_rel / total
        return a_rel

    def score_box_density(
        self,
        a_rel: np.ndarray,
        box_xyxy: Sequence[float],
        img_wh: Tuple[int, int],
    ) -> float:
        """Mean normalized relative attention density inside `box_xyxy` (with 1-cell padding)."""
        gh, gw = a_rel.shape
        w, h = img_wh
        x1 = int(math.floor(gw * float(box_xyxy[0]) / max(1, w))) - self.box_pad_cells
        y1 = int(math.floor(gh * float(box_xyxy[1]) / max(1, h))) - self.box_pad_cells
        x2 = int(math.ceil(gw * float(box_xyxy[2]) / max(1, w))) + self.box_pad_cells
        y2 = int(math.ceil(gh * float(box_xyxy[3]) / max(1, h))) + self.box_pad_cells

        x1 = max(0, min(gw - 1, x1))
        y1 = max(0, min(gh - 1, y1))
        x2 = max(x1 + 1, min(gw, x2))
        y2 = max(y1 + 1, min(gh, y2))

        patch = a_rel[y1:y2, x1:x2]
        return float(patch.mean()) if patch.size > 0 else 0.0

    def arbitrate_tie(
        self,
        img: Image.Image,
        question: str,
        referring_span: str,
        tie_candidates: Sequence[Dict[str, Any]],
        layers: Optional[Sequence[int]] = None,
        cache_generic_for_id: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], List[float], np.ndarray]:
        """Select the winning candidate from `tie_candidates` using relative attention density."""
        a_rel = self.compute_relative_attention_map(
            img,
            question,
            referring_span,
            layers=layers,
            cache_generic_for_id=cache_generic_for_id,
        )
        densities = [self.score_box_density(a_rel, c["box"], img.size) for c in tie_candidates]
        best_idx = int(np.argmax(densities))
        return dict(tie_candidates[best_idx]), densities, a_rel

    def propose_peak_box_from_attention(
        self,
        a_rel: np.ndarray,
        img_wh: Tuple[int, int],
        box_frac: float = 0.25,
        suppress_boxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> List[float]:
        """Propose a crop around peak relative attention (for ActiveScope-2B comparison baseline)."""
        grid = a_rel.copy()
        gh, gw = grid.shape
        w, h = img_wh
        if suppress_boxes:
            for b in suppress_boxes:
                sx1 = max(0, int(math.floor(gw * b[0] / max(1, w))))
                sy1 = max(0, int(math.floor(gh * b[1] / max(1, h))))
                sx2 = min(gw, int(math.ceil(gw * b[2] / max(1, w))))
                sy2 = min(gh, int(math.ceil(gh * b[3] / max(1, h))))
                grid[sy1:sy2, sx1:sx2] = 0.0

        flat_idx = int(np.argmax(grid))
        cy_g, cx_g = divmod(flat_idx, gw)
        cx = (cx_g + 0.5) * w / gw
        cy = (cy_g + 0.5) * h / gh
        bw = w * box_frac
        bh = h * box_frac
        return [
            max(0.0, cx - bw / 2.0),
            max(0.0, cy - bh / 2.0),
            min(float(w), cx + bw / 2.0),
            min(float(h), cy + bh / 2.0),
        ]
