"""Model wrappers for Qwen3-VL-2B-Instruct and Florence-2-base (T4 FP16 / L4 BF16)."""

from __future__ import annotations

import gc
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image


def resolve_dtype(dtype_str: str) -> torch.dtype:
    s = dtype_str.lower()
    if s in ("bf16", "bfloat16"):
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if s in ("fp32", "float32"):
        return torch.float32
    return torch.float16


class QwenVLM:
    """Wrapper around Qwen3-VL-2B-Instruct supporting MCQ logit probs, open-ended gen, and hooks."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-2B-Instruct",
        dtype: str = "float16",
        device: str = "cuda:0",
    ) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.dtype = resolve_dtype(dtype)
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        try:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=self.dtype, device_map=device
            ).eval()
        except TypeError:
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=self.dtype, device_map=device
            ).eval()

        # Left-padding is critical for batched prefill / generation on decoder-only VLMs
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
            if self.processor.tokenizer.pad_token_id is None:
                self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

        self.merge_size: int = int(
            getattr(getattr(self.processor, "image_processor", None), "merge_size", 2)
        )
        tk = self.processor.tokenizer
        self.yes_id: int = tk.encode("Yes", add_special_tokens=False)[0]
        self.no_id: int = tk.encode("No", add_special_tokens=False)[0]
        self.letter_ids: Dict[str, int] = {
            L: tk.encode(L, add_special_tokens=False)[0] for L in "ABCDEF"
        }

    def _build_inputs(
        self,
        parts: Sequence[Tuple[str, Any]],
        add_generation_prompt: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], int]:
        content = [
            {"type": "text", "text": val} if kind == "text" else {"type": "image", "image": val}
            for kind, val in parts
        ]
        msgs = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        n_tok = 0
        if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
            n_tok = int(inputs["image_grid_thw"].prod(dim=-1).sum().item() // (self.merge_size ** 2))
        return inputs, n_tok

    @torch.no_grad()
    def ask_text(
        self,
        parts: Sequence[Tuple[str, Any]],
        max_new_tokens: int = 32,
    ) -> Tuple[str, int]:
        inputs, n_tok = self._build_inputs(parts, add_generation_prompt=True)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1] :]
        text = self.processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
        return text, n_tok

    @torch.no_grad()
    def ask_mcq_probs(
        self,
        parts: Sequence[Tuple[str, Any]],
        num_options: int = 4,
    ) -> Tuple[np.ndarray, int]:
        """Exact 1-token forward pass returning FP32 softmax probs over A..D (0 parse failures)."""
        inputs, n_tok = self._build_inputs(parts, add_generation_prompt=True)
        logits = self.model(**inputs, use_cache=False).logits[0, -1].float()
        ids = [self.letter_ids[L] for L in "ABCDEF"[:num_options]]
        probs = torch.softmax(logits[ids], dim=-1).cpu().numpy()
        return probs, n_tok

    @torch.no_grad()
    def yes_no_margin_parts(self, parts: Sequence[Tuple[str, Any]]) -> Tuple[float, float]:
        inputs, _ = self._build_inputs(parts, add_generation_prompt=True)
        logits = self.model(**inputs, use_cache=False).logits[0, -1].float()
        margin = float((logits[self.yes_id] - logits[self.no_id]).item())
        p_yes = float(torch.sigmoid(torch.tensor(margin)).item())
        return margin, p_yes

    @torch.no_grad()
    def yes_no_margin_single(self, image: Image.Image, prompt: str) -> Tuple[float, float]:
        return self.yes_no_margin_parts([("img", image), ("text", prompt)])

    @torch.no_grad()
    def yes_no_margin_batch(
        self,
        images: Sequence[Image.Image],
        prompts: Sequence[str],
        batch_size: int = 4,
    ) -> List[Tuple[float, float]]:
        """Batched FP32 (logit_margin, p_yes) scoring across multiple candidate crops.

        Falls back to per-item scoring automatically if a batch hits OOM or shape mismatch.
        """
        assert len(images) == len(prompts)
        if not images:
            return []
        results: List[Tuple[float, float]] = []
        for start in range(0, len(images), batch_size):
            batch_imgs = images[start : start + batch_size]
            batch_txts = prompts[start : start + batch_size]
            if len(batch_imgs) == 1:
                results.append(self.yes_no_margin_single(batch_imgs[0], batch_txts[0]))
                continue
            try:
                convs = [
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": im},
                                {"type": "text", "text": tx},
                            ],
                        }
                    ]
                    for im, tx in zip(batch_imgs, batch_txts)
                ]
                try:
                    inputs = self.processor.apply_chat_template(
                        convs,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                        return_tensors="pt",
                        processor_kwargs={"padding": True},
                    ).to(self.model.device)
                except TypeError:
                    inputs = self.processor.apply_chat_template(
                        convs,
                        tokenize=True,
                        add_generation_prompt=True,
                        padding=True,
                        return_dict=True,
                        return_tensors="pt",
                    ).to(self.model.device)
                logits = self.model(**inputs, use_cache=False).logits[:, -1].float()
                margins = (logits[:, self.yes_id] - logits[:, self.no_id]).cpu().tolist()
                for m in margins:
                    results.append((float(m), float(1.0 / (1.0 + np.exp(-np.clip(m, -40.0, 40.0))))))
            except (torch.cuda.OutOfMemoryError, RuntimeError):
                torch.cuda.empty_cache()
                for im, tx in zip(batch_imgs, batch_txts):
                    results.append(self.yes_no_margin_single(im, tx))
        return results

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class FlorenceGrounderModel:
    """Wrapper around florence-community/Florence-2-base supporting single & batched grounding."""

    TASK = "<CAPTION_TO_PHRASE_GROUNDING>"

    def __init__(
        self,
        model_id: str = "florence-community/Florence-2-base",
        dtype: str = "float16",
        device: str = "cuda:0",
        num_beams: int = 3,
        max_new_tokens: int = 128,
    ) -> None:
        from transformers import AutoProcessor

        self.model_id = model_id
        self.dtype = resolve_dtype(dtype)
        self.device = device
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model_id)

        try:
            from transformers import Florence2ForConditionalGeneration

            try:
                self.model = Florence2ForConditionalGeneration.from_pretrained(
                    model_id, dtype=self.dtype
                ).to(device).eval()
            except TypeError:
                self.model = Florence2ForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=self.dtype
                ).to(device).eval()
        except ImportError:
            from transformers import AutoModelForCausalLM

            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=self.dtype, trust_remote_code=True
            ).to(device).eval()

    @torch.no_grad()
    def ground_single(self, image: Image.Image, phrase: str) -> List[List[float]]:
        """Return ALL bounding boxes [[x1, y1, x2, y2], ...] in pixel coords of `image`."""
        inputs = self.processor(
            text=self.TASK + phrase, images=image, return_tensors="pt"
        ).to(self.device, self.dtype)
        ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            num_beams=self.num_beams,
            do_sample=False,
        )
        text = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        out = self.processor.post_process_generation(text, task=self.TASK, image_size=image.size)
        boxes = out.get(self.TASK, {}).get("bboxes", [])
        return [[float(x) for x in b] for b in boxes]

    @torch.no_grad()
    def ground_batch(
        self,
        images: Sequence[Image.Image],
        phrases: Sequence[str],
        batch_size: int = 4,
    ) -> List[List[List[float]]]:
        assert len(images) == len(phrases)
        if not images:
            return []
        if len(images) == 1:
            return [self.ground_single(images[0], phrases[0])]
        results: List[List[List[float]]] = []
        for start in range(0, len(images), batch_size):
            b_imgs = list(images[start : start + batch_size])
            b_phs = list(phrases[start : start + batch_size])
            if len(b_imgs) == 1:
                results.append(self.ground_single(b_imgs[0], b_phs[0]))
                continue
            try:
                texts = [self.TASK + ph for ph in b_phs]
                inputs = self.processor(
                    text=texts, images=b_imgs, padding=True, return_tensors="pt"
                ).to(self.device, self.dtype)
                ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    num_beams=self.num_beams,
                    do_sample=False,
                )
                decoded = self.processor.batch_decode(ids, skip_special_tokens=False)
                for text, im in zip(decoded, b_imgs):
                    out = self.processor.post_process_generation(
                        text, task=self.TASK, image_size=im.size
                    )
                    boxes = out.get(self.TASK, {}).get("bboxes", [])
                    results.append([[float(x) for x in b] for b in boxes])
            except (torch.cuda.OutOfMemoryError, RuntimeError, ValueError):
                torch.cuda.empty_cache()
                for im, ph in zip(b_imgs, b_phs):
                    results.append(self.ground_single(im, ph))
        return results

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
