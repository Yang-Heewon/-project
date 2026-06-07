"""Qwen critic adapter.

Qwen critic은 TextGrad-style prompt optimization에서 VLM output과 GT report의 차이를 읽고
다음 candidate STYLE_PROFILE을 제안하는 텍스트 전용 모델이다.
MedGemma 같은 VLM generator와 분리되어 있어서 critic만 Qwen/Claude/GPT 계열로 교체할 수 있다.
"""

from __future__ import annotations

import json
from typing import Any

from vision_rag_cxr.models.base import BaseCritic


class QwenCritic(BaseCritic):
    """Qwen 계열 critic model wrapper.

    ``serve_backend: placeholder``이면 배선 확인용 고정 문구를 반환한다.
    ``serve_backend: transformers``이면 HuggingFace cache/local model을 lazy loading해서 실제 rewrite를 수행한다.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.backend = str(config.get("serve_backend", config.get("backend", "placeholder"))).lower()
        self.model_name_or_path = config.get("model_name_or_path", "Qwen/Qwen3.5-9B")
        self._loaded = False
        self.model = None
        self.tokenizer = None
        self.torch = None
        self.torch_dtype = None

    def load(self) -> None:
        """critic model을 필요할 때만 GPU에 올린다."""
        if self._loaded:
            return
        if self.backend in {"placeholder", "dummy", "mock"}:
            self._loaded = True
            return
        if self.backend != "transformers":
            raise ValueError(f"지원하지 않는 Qwen critic backend입니다: {self.backend}")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        dtype_name = str(self.config.get("dtype", "bfloat16"))
        self.torch_dtype = getattr(torch, dtype_name, torch.bfloat16)
        local_files_only = bool(self.config.get("local_files_only", False))
        trust_remote_code = bool(self.config.get("trust_remote_code", False))

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs: dict[str, Any] = {
            "local_files_only": local_files_only,
            "trust_remote_code": trust_remote_code,
        }
        if self.config.get("device_map", "auto"):
            model_kwargs["device_map"] = self.config.get("device_map", "auto")
        max_memory = self.config.get("max_memory")
        if isinstance(max_memory, dict) and max_memory:
            # CUDA_VISIBLE_DEVICES가 2개면 여기 key 0/1은 visible local GPU id다.
            model_kwargs["max_memory"] = {int(k) if str(k).isdigit() else k: v for k, v in max_memory.items()}

        attn_impl = self.config.get("attn_implementation")
        if attn_impl:
            # Older CUDA drivers / Titan X cards often fail in SDPA for Qwen3.5.
            # eager attention is slower but much more robust for critic-side prompt rewriting.
            model_kwargs["attn_implementation"] = attn_impl

        quantization = str(self.config.get("quantization", "") or "").lower()
        load_in_4bit = bool(self.config.get("load_in_4bit", False)) or quantization in {"4bit", "bnb_4bit"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self.torch_dtype,
                bnb_4bit_quant_type=str(self.config.get("bnb_4bit_quant_type", "nf4")),
            )
        else:
            model_kwargs["torch_dtype"] = self.torch_dtype

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name_or_path, **model_kwargs)
        self.model.eval()
        self._loaded = True

    def _generate(self, user_prompt: str, system_prompt: str | None = None) -> str:
        self.load()
        if self.backend in {"placeholder", "dummy", "mock"}:
            return (
                "Produce concise chest X-ray impressions.\n"
                "Preserve visible 14-label abnormal findings and anatomy consistency.\n"
                "Do not improve wording by suppressing lesions.\n"
                "Avoid unsupported normal conclusions."
            )

        system = system_prompt or "You are a rigorous radiology prompt optimization critic. Return only the requested text."
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_prompt},
        ]
        try:
            # Qwen3 계열은 enable_thinking=False를 지원한다. 지원되면 reasoning trace 없이
            # 최종 prompt text만 생성하게 한다.
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt")
        inputs = inputs.to(self.model.device)

        temperature = float(self.config.get("temperature", 0.2))
        generation_kwargs = {
            "max_new_tokens": int(self.config.get("max_new_tokens", 768)),
            "do_sample": temperature > 0.0,
            "temperature": temperature if temperature > 0.0 else None,
            "top_p": float(self.config.get("top_p", 0.9)),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        generation_kwargs = {k: v for k, v in generation_kwargs.items() if v is not None}
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **generation_kwargs)
        new_tokens = output[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def critique(self, prediction: str, target: str, sample: dict, metrics: dict) -> str:
        """한 sample의 prediction-target 차이를 critic feedback으로 변환한다."""
        payload = {
            "uid": sample.get("uid"),
            "mesh": sample.get("mesh", sample.get("MeSH", "")),
            "problems": sample.get("problems", sample.get("Problems", "")),
            "gt_impression": target,
            "prediction": prediction,
            "metrics": metrics,
        }
        prompt = (
            "Analyze this chest X-ray prompt optimization case. Focus on missed visible lesions, "
            "false normal conclusions, hallucinated findings, and anatomy inconsistency.\n\n"
            f"CASE_JSON:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
            "Return a concise critique with concrete prompt-edit advice."
        )
        return self._generate(prompt)

    def rewrite_style_profile(self, current_style_profile: str, critiques: list[str], metric_summary: dict) -> str:
        """여러 feedback과 metric summary를 바탕으로 다음 STYLE_PROFILE 후보를 만든다."""
        prompt = f"""
We are optimizing only the STYLE_PROFILE fragment for a chest X-ray VLM.
The VLM weights must not change.
The new STYLE_PROFILE must improve GT impression faithfulness while preserving visible lesion localization ability.

Hard constraints:
- Do not suppress visible abnormalities to make a cleaner impression.
- Preserve CheXbert/CheXpert 14-label abnormal findings.
- Preserve lesion/anatomy consistency.
- Avoid unsupported normal conclusions.
- Keep the style profile short enough to fit inside repeated experiments.

Current STYLE_PROFILE:
{current_style_profile}

Metric summary and gate status:
{json.dumps(metric_summary, ensure_ascii=False, indent=2)}

Critiques / failure cases:
{chr(10).join(f"- {c}" for c in critiques[:50])}

Return exactly this format and nothing else:
<STYLE_PROFILE>
...revised style profile...
</STYLE_PROFILE>

Do not include analysis, reasoning, markdown, bullet explanations, or a thinking process outside the tags.
""".strip()
        return self._generate(prompt)
