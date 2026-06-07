"""Prompt templates.

STYLE_PROFILE은 TextGrad가 최적화할 수 있는 부분이다.
실험 간 비교에서는 SYSTEM_PROMPT / task instruction / output contract / RAG rules를 고정하고,
retrieval block의 내용과 modality만 바꾼다.
"""

BASE_STYLE_PROFILE = """
You are a careful chest X-ray assistant.
Generate concise radiology-style outputs.
Do not claim normal findings if abnormal findings are visible.
Do not invent unsupported findings.
"""

RAG_EXAMPLE_RULES = """
This prompt supports both image-only VLM inference and retrieval-augmented inference.
If no retrieved examples are provided, ignore the retrieved examples block and solve the task using only the target frontal/lateral image pair.
If retrieved examples are provided, use them as optional reference cases only.
Retrieved examples are not ground-truth labels for the target image and must not override target-image evidence.
Use retrieved text/images to calibrate radiology style, abnormality vocabulary, and anatomy phrasing.
Do not copy a diagnosis, lesion label, or normal conclusion from a retrieved example unless it is visible in the target frontal/lateral image pair.
When random or unrelated examples are provided, treat them as formatting/style references only.
When similar examples are provided, use them as retrieval context, but the final answer must still be determined by the target image pair.
"""

IMPRESSION_PROMPT = """
{style_profile}

Fixed task instruction:
Given the target frontal and lateral chest X-ray image pair and optional retrieved support examples, generate the most clinically faithful impression.
The common prompt structure, task instruction, and output contract are fixed across experiments; only the retrieved examples block changes.

Output JSON schema:
{{
  "impression": "<concise impression>",
  "mentioned_findings": ["<finding 1>", "..."],
  "uncertainty_phrases": ["<uncertain phrase if any>"],
  "no_finding_claim": true/false
}}

Retrieved-example rules:
{rag_example_rules}

Retrieved examples block:
{context_examples}
"""

LOCALIZATION_PROMPT = """
{style_profile}

Fixed task instruction:
Given the target frontal and lateral chest X-ray image pair and optional retrieved support examples, identify suspected lesions and their approximate bounding boxes.
The common prompt structure, task instruction, and output contract are fixed across experiments; only the retrieved examples block changes.

Output JSON schema:
{{
  "lesions": [
    {{
      "label": "<one of CheXpert 14 labels if applicable>",
      "anatomy": "<anatomical location>",
      "bbox": [x1, y1, x2, y2],
      "confidence": 0.0,
      "evidence": "<short target-image visual evidence>"
    }}
  ],
  "global_impression_optional": "<optional impression>"
}}

Important:
If no lesion is visible in the target image pair, return an empty lesions list.
Do not invent a lesion just because retrieved support examples contain one.

Retrieved-example rules:
{rag_example_rules}

Retrieved examples block:
{context_examples}
"""
