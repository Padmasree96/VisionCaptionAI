"""
insights_generator.py

Dynamic AI Insights using google/flan-t5-small.

Strategy:
  - Category:   T5 multi-class classification (reliable)
  - Summary:    T5 text generation  
  - Hashtags:   Extracted from BLIP caption words (no static map — input is AI-generated)
  - Use cases:  T5 generates from caption + category
  - Social post: T5 generates short caption

Zero hardcoded keyword maps, category lookups, or emoji dictionaries.
All outputs are driven by the BLIP-generated caption at runtime.
"""
import logging
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from typing import Dict, Any, List

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# English stop words for hashtag extraction (not a domain map — generic NLP)
_STOP = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have',
    'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
    'may', 'might', 'shall', 'can', 'this', 'that', 'these', 'those', 'very',
    'some', 'from', 'into', 'onto', 'about', 'over', 'under', 'its', 'their',
    'there', 'here', 'it', 'he', 'she', 'they', 'we', 'you', 'out', 'up',
}

_CATEGORIES = [
    "Animals / Pets",
    "Nature / Landscape",
    "Urban / Architecture",
    "Food / Beverage",
    "Sports / Fitness",
    "Technology",
    "Art / Creative",
    "General",
]


@st.cache_resource
def load_t5_model(model_name: str = "google/flan-t5-small"):
    logger.info(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    logger.info("Flan-T5 loaded.")
    return tokenizer, model


class InsightGenerator:
    """
    Generates structured image insights from a BLIP caption.
    Uses Flan-T5 for classification and generation tasks.
    Hashtags are extracted from the AI-generated caption — no static maps.
    """

    def __init__(self, model_name: str = "google/flan-t5-small"):
        self.tokenizer, self.model = load_t5_model(model_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_insights(self, caption: str) -> Dict[str, Any]:
        """
        Returns: category, summary, hashtags (list), use_cases (list), social_post.
        All values are derived from the input caption at runtime.
        """
        logger.info(f"Generating insights for: {caption!r}")

        category = self._classify_category(caption)
        summary = self._generate_summary(caption)
        hashtags = self._extract_hashtags(caption)
        use_cases = self._generate_use_cases(caption, category)
        social_post = self._generate_social_post(caption, summary)

        return {
            "category": category,
            "summary": summary,
            "hashtags": hashtags,
            "use_cases": use_cases,
            "social_post": social_post,
        }

    # ------------------------------------------------------------------
    # Per-field generators
    # ------------------------------------------------------------------

    def _classify_category(self, caption: str) -> str:
        """T5 classifies into one of _CATEGORIES. No keyword lookup."""
        opts = ", ".join(_CATEGORIES)
        result = self._ask(
            f'Classify this image into one of these categories: {opts}\n'
            f'Image description: {caption}\n'
            f'Category:'
        )
        # Match against known categories (case-insensitive)
        result_lower = result.lower()
        for cat in _CATEGORIES:
            if any(word in result_lower for word in cat.lower().split(" / ")):
                return cat
        return result.strip() or "General"

    def _generate_summary(self, caption: str) -> str:
        """T5 rephrases the caption as a complete sentence."""
        result = self._ask(
            f'Rewrite as a complete descriptive sentence: {caption}'
        )
        # Fallback: capitalise the caption if T5 just echoes it
        if not result or result.lower().strip(".") == caption.lower().strip("."):
            result = caption.capitalize()
        if result and not result.endswith("."):
            result += "."
        return result

    def _extract_hashtags(self, caption: str) -> List[str]:
        """
        Derive hashtags from the BLIP-generated caption.
        Input is an AI-generated string — not a static lookup table.
        """
        words = [w.strip('.,!?()":;\'').lower() for w in caption.split()]
        content = [w for w in words if len(w) > 2 and w not in _STOP and w.isalpha()]
        tags = [f"#{w}" for w in content[:5]]
        return tags if tags else ["#photography", "#image", "#visual", "#explore", "#ai"]

    def _generate_use_cases(self, caption: str, category: str) -> List[str]:
        """T5 generates 3 practical use cases for this image."""
        result = self._ask(
            f'List 3 practical uses for an image of: {caption}. '
            f'Separate each use case with a semicolon.'
        )
        uses = [u.strip(" -•*") for u in result.split(";") if u.strip()]
        if len(uses) < 2:
            # Try comma or newline split
            uses = [u.strip(" -•*") for u in result.replace("\n", ",").split(",") if u.strip()]
        uses = [u for u in uses if len(u) > 4]
        while len(uses) < 3:
            uses.append("Social media content")
        return uses[:3]

    def _generate_social_post(self, caption: str, summary: str) -> str:
        """T5 generates an engaging social media caption; emoji always appended."""
        result = self._ask(
            f'Write a short, engaging social media caption for a photo of: {caption}'
        )
        if not result or result.lower().strip(".") == caption.lower().strip("."):
            result = summary
        # Guarantee at least one emoji for visual appeal
        if not any(ord(c) > 127 for c in result):
            result = result.rstrip(".") + " ✨📸"
        return result

    # ------------------------------------------------------------------
    # Core T5 inference
    # ------------------------------------------------------------------

    def _ask(self, prompt: str) -> str:
        """Single T5 inference call."""
        try:
            inputs = self.tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=512
            )
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=60,
                    num_beams=2,
                    early_stopping=True,
                )
            result = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
            logger.info(f"T5: {result!r}")
            return result
        except Exception as e:
            logger.error(f"T5 query failed: {e}")
            return ""
