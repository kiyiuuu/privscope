"""LLM-based field extraction from normalized privacy policy text."""

import json
from typing import List, Dict, Any
from openai import OpenAI
from config.settings import settings
from config.prompts import PROMPT_TEMPLATES
from utils import logger, timeit, safe_json_parse


class LLMFieldExtractor:
    """Use LLM to extract structured privacy fields from normalized text."""

    def __init__(self):
        self.client = self._init_client()
        self.model = settings.llm_model_name
        self.prompt_template = PROMPT_TEMPLATES["field_extraction"]

    def _init_client(self) -> OpenAI:
        """Initialize LLM client (Ollama local or OpenAI fallback)."""
        try:
            client = OpenAI(
                base_url=settings.llm_api_base,
                api_key=settings.llm_api_key,
            )
            # Test connection
            client.models.list()
            logger.info(f"Connected to LLM API at {settings.llm_api_base}")
            return client
        except Exception as e:
            logger.warning(f"Cannot connect to Ollama: {e}")
            if settings.use_openai_fallback and settings.openai_api_key:
                logger.info("Falling back to OpenAI API")
                return OpenAI(api_key=settings.openai_api_key)
            raise RuntimeError(
                "No LLM backend available. "
                "Start Ollama or set OPENAI_API_KEY."
            )

    @timeit
    def extract(self, policy_text: str) -> List[Dict[str, str]]:
        """
        Extract structured privacy fields from policy text.

        Args:
            policy_text: Normalized privacy policy text

        Returns:
            List of extracted field dicts with keys:
            data_type, purpose, scenario, shared_with, storage_duration
        """
        if not policy_text or len(policy_text.strip()) < 10:
            logger.warning("Policy text is empty or too short")
            return []

        prompt = self.prompt_template.format(policy_text=policy_text[:6000])

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个精确的隐私政策数据提取器。只返回JSON，不返回其他内容。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
            )
            raw_output = response.choices[0].message.content.strip()
            logger.info(f"LLM returned {len(raw_output)} chars")
        except Exception as e:
            logger.error(f"LLM API call failed: {e}")
            raise

        fields = self._parse_output(raw_output)
        logger.info(f"LLM extracted {len(fields)} fields")
        return fields

    def _parse_output(self, raw: str) -> List[Dict[str, str]]:
        """Parse LLM output into structured field list."""
        try:
            data = safe_json_parse(raw)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM JSON output: {e}")
            logger.debug(f"Raw output: {raw[:500]}")
            return []

        if isinstance(data, list):
            fields = data
        elif isinstance(data, dict):
            # Try common keys
            for key in ["fields", "data", "collections", "results", "items"]:
                if key in data and isinstance(data[key], list):
                    fields = data[key]
                    break
            else:
                fields = [data]
        else:
            logger.warning(f"Unexpected LLM output type: {type(data)}")
            return []

        return self._validate_fields(fields)

    def _validate_fields(self, fields: List[Any]) -> List[Dict[str, str]]:
        """Validate and normalize extracted fields."""
        required_keys = {
            "data_type": "未说明",
            "purpose": "未说明",
            "scenario": "未说明",
            "shared_with": "未说明",
            "storage_duration": "未说明",
        }
        validated = []
        for item in fields:
            if not isinstance(item, dict):
                continue
            entry = {}
            for key, default in required_keys.items():
                value = item.get(key, default)
                entry[key] = str(value) if value else default
            if entry["data_type"] != "未说明":
                validated.append(entry)
        return validated

    def extract_batch(self, texts: List[str]) -> List[List[Dict[str, str]]]:
        """Extract fields from multiple policy texts."""
        return [self.extract(text) for text in texts]
