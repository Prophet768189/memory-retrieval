from __future__ import annotations

import os
import json
import asyncio
from pathlib import Path
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from openai import AsyncOpenAI

from .logger import get_logger

logger = get_logger("vectorize_service")


class VectorizeProvider(str, Enum):
    """Vectorization service provider enum"""

    DEEPINFRA = "deepinfra"
    VLLM = "vllm"


@dataclass
class VectorizeConfig:
    """Vectorize API configuration class"""

    provider: VectorizeProvider = VectorizeProvider.DEEPINFRA
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    timeout: int = 30
    max_retries: int = 3
    batch_size: int = 10
    max_concurrent_requests: int = 5
    encoding_format: str = "float"
    dimensions: int = 1024

    @staticmethod
    def _load_config_file() -> Optional[Dict[str, Any]]:
        """Load configuration from vectorize_config.json file"""
        try:
            # Try to find config file in the same directory as this module
            config_path = Path(__file__).parent / "vectorize_config.json"
            if config_path.exists():
                with open(config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                    logger.info(f"Loaded configuration from {config_path}")
                    return config
            else:
                logger.debug(
                    f"Config file not found at {config_path}, using defaults and environment variables"
                )
                return None
        except Exception as e:
            logger.warning(
                f"Failed to load config file: {e}, falling back to environment variables"
            )
            return None

    def __post_init__(self):
        """Load configuration values from config file, then environment variables as fallback"""
        # Load config from file
        config_file = self._load_config_file()

        # Helper function to get value from config file, env var, or default
        def get_config_value(key: str, env_key: str, default: Any):
            # Priority: config file > environment variable > default
            if config_file and key in config_file:
                value = config_file[key]
                if value:
                    return value
            env_value = os.getenv(env_key)
            if env_value:
                return env_value
            return default

        # Handle provider
        provider_str = None
        if config_file and "provider" in config_file:
            provider_str = str(config_file["provider"]).lower()
        elif os.getenv("VECTORIZE_PROVIDER"):
            provider_str = os.getenv("VECTORIZE_PROVIDER").lower()

        if provider_str:
            try:
                self.provider = VectorizeProvider(provider_str)
            except ValueError:
                logger.error(
                    f"Invalid provider '{provider_str}', expected one of {[p.value for p in VectorizeProvider]}"
                )
                raise ValueError(
                    f"Invalid provider '{provider_str}', expected one of {[p.value for p in VectorizeProvider]}"
                )

        # Load api_key (allow empty string from config)
        if not self.api_key:
            self.api_key = get_config_value("api_key", "VECTORIZE_API_KEY", "")
            if self.provider == VectorizeProvider.VLLM and not self.api_key:
                self.api_key = "EMPTY"

        # Load base_url (allow empty string from config)
        if not self.base_url:
            default_url = "https://api.deepinfra.com/v1/openai"
            if self.provider == VectorizeProvider.VLLM:
                default_url = "http://localhost:8000/v1"  # Standard vLLM port
            self.base_url = get_config_value(
                "base_url", "VECTORIZE_BASE_URL", default_url
            )

        # Load model
        if not self.model:
            self.model = get_config_value(
                "model", "VECTORIZE_MODEL", "Qwen/Qwen3-Embedding-4B"
            )

        # Load timeout
        if self.timeout == 30:
            timeout_val = get_config_value("timeout", "VECTORIZE_TIMEOUT", "30")
            self.timeout = int(timeout_val) if timeout_val else 30

        # Load max_retries
        if self.max_retries == 3:
            retries_val = get_config_value("max_retries", "VECTORIZE_MAX_RETRIES", "3")
            self.max_retries = int(retries_val) if retries_val else 3

        # Load batch_size
        if self.batch_size == 10:
            batch_val = get_config_value("batch_size", "VECTORIZE_BATCH_SIZE", "10")
            self.batch_size = int(batch_val) if batch_val else 10

        # Load max_concurrent_requests
        if self.max_concurrent_requests == 5:
            concurrent_val = get_config_value(
                "max_concurrent_requests", "VECTORIZE_MAX_CONCURRENT", "5"
            )
            self.max_concurrent_requests = int(concurrent_val) if concurrent_val else 5

        # Load encoding_format
        if self.encoding_format == "float":
            self.encoding_format = get_config_value(
                "encoding_format", "VECTORIZE_ENCODING_FORMAT", "float"
            )

        # Load dimensions
        if self.dimensions == 1024:
            dims_val = get_config_value("dimensions", "VECTORIZE_DIMENSIONS", "1024")
            self.dimensions = int(dims_val) if dims_val else 1024


class VectorizeError(Exception):
    """Vectorize API error exception class"""

    pass


@dataclass
class UsageInfo:
    """Token usage information"""

    prompt_tokens: int
    total_tokens: int

    @classmethod
    def from_openai_usage(cls, usage) -> "UsageInfo":
        """Create UsageInfo object from OpenAI usage object"""
        return cls(prompt_tokens=usage.prompt_tokens, total_tokens=usage.total_tokens)


class VectorizeService:
    """
    Generic vectorization service class (supports DeepInfra, vLLM and other OpenAI-compatible interfaces)
    """

    def __init__(self, config: Optional[VectorizeConfig] = None):
        if config is None:
            config = VectorizeConfig()

        # Normalize configuration
        base_url = config.base_url or ""
        if base_url and not (
            base_url.startswith("http://") or base_url.startswith("https://")
        ):
            # Default based on provider, or default to https
            base_url = f"https://{base_url}"

        config.base_url = base_url

        self.config = config
        self.client: Optional[AsyncOpenAI] = None
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._semaphore_loop: Optional[asyncio.AbstractEventLoop] = None

        logger.info(
            f"Initialized Vectorize Service | provider={config.provider.value} | model={config.model} | base_url={config.base_url}"
        )

    async def __aenter__(self):
        await self._ensure_client()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def _ensure_client(self):
        if self.client is None:
            self.client = AsyncOpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout,
            )

    async def close(self):
        if self.client:
            await self.client.close()
            self.client = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        """
        Get or create a Semaphore for the current event loop.
        This ensures the Semaphore is always bound to the correct event loop,
        even when the service instance is used across different event loops.
        """
        current_loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not current_loop:
            # Create a new Semaphore for the current event loop
            self._semaphore = asyncio.Semaphore(self.config.max_concurrent_requests)
            self._semaphore_loop = current_loop
        return self._semaphore

    async def _make_request(
        self,
        texts: List[str],
        instruction: Optional[str] = None,
        is_query: bool = False,
    ):
        await self._ensure_client()
        if not self.config.model:
            raise VectorizeError("Embedding model is not configured.")

        # If is_query=True, wrap text with instruction format
        if is_query:
            default_instruction = (
                "Given a search query, retrieve relevant passages that answer the query"
            )
            final_instruction = (
                instruction if instruction is not None else default_instruction
            )
            formatted_texts = [
                f"Instruct: {final_instruction}\nQuery: {text}" for text in texts
            ]
        else:
            formatted_texts = texts

        semaphore = self._get_semaphore()
        async with semaphore:
            for attempt in range(self.config.max_retries):
                try:
                    request_kwargs = {
                        "model": self.config.model,
                        "input": formatted_texts,
                        "encoding_format": self.config.encoding_format,
                    }

                    # Only add dimensions parameter if provider is NOT vllm
                    # vLLM typically doesn't support 'dimensions' param in OpenAI API compatibility layer yet
                    # We handle vLLM via client-side truncation in _parse_embeddings_response
                    if self.config.dimensions and self.config.dimensions > 0:
                        if self.config.provider != VectorizeProvider.VLLM:
                            request_kwargs["dimensions"] = self.config.dimensions

                    response = await self.client.embeddings.create(**request_kwargs)
                    return response

                except Exception as e:
                    logger.error(f"Vectorize API error (attempt {attempt + 1}): {e}")
                    if attempt < self.config.max_retries - 1:
                        await asyncio.sleep(2**attempt)
                        continue
                    else:
                        raise VectorizeError(f"API request failed: {e}")

    async def get_embedding(
        self, text: str, instruction: Optional[str] = None, is_query: bool = False
    ) -> np.ndarray:
        response = await self._make_request([text], instruction, is_query)
        if not response.data:
            raise VectorizeError("Invalid API response: missing data")
        return np.array(self._parse_embeddings_response(response)[0], dtype=np.float32)

    async def get_embedding_with_usage(
        self, text: str, instruction: Optional[str] = None, is_query: bool = False
    ) -> Tuple[np.ndarray, Optional[UsageInfo]]:
        response = await self._make_request([text], instruction, is_query)
        if not response.data:
            raise VectorizeError("Invalid API response: missing data")

        embeddings = self._parse_embeddings_response(response)
        embedding = np.array(embeddings[0], dtype=np.float32)
        usage_info = (
            UsageInfo.from_openai_usage(response.usage) if response.usage else None
        )
        return embedding, usage_info

    async def get_embeddings(
        self,
        texts: List[str],
        instruction: Optional[str] = None,
        is_query: bool = False,
    ) -> List[np.ndarray]:
        if not texts:
            return []

        if len(texts) <= self.config.batch_size:
            response = await self._make_request(texts, instruction, is_query)
            return self._parse_embeddings_response(response)

        embeddings = []
        for i in range(0, len(texts), self.config.batch_size):
            batch_texts = texts[i : i + self.config.batch_size]
            response = await self._make_request(batch_texts, instruction, is_query)
            embeddings.extend(self._parse_embeddings_response(response))
            if i + self.config.batch_size < len(texts):
                await asyncio.sleep(0.1)
        return embeddings

    def _parse_embeddings_response(self, response) -> List[np.ndarray]:
        if not response.data:
            raise VectorizeError("Invalid API response: missing data")

        embeddings = []
        for item in response.data:
            emb = np.array(item.embedding, dtype=np.float32)
            # Client-side truncation if configured and necessary
            if (
                self.config.dimensions
                and self.config.dimensions > 0
                and len(emb) > self.config.dimensions
            ):
                emb = emb[: self.config.dimensions]
                # Optional: Re-normalize if needed. Usually safer to re-normalize after truncation
                # to maintain unit length for cosine similarity.
                norm = np.linalg.norm(emb)
                if norm > 0:
                    emb = emb / norm

            embeddings.append(emb)
        return embeddings

    async def get_embeddings_batch(
        self,
        text_batches: List[List[str]],
        instruction: Optional[str] = None,
        is_query: bool = False,
    ) -> List[List[np.ndarray]]:
        tasks = [
            self.get_embeddings(batch, instruction, is_query) for batch in text_batches
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        embeddings_batches = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Error processing batch {i}: {result}")
                embeddings_batches.append([])
            else:
                embeddings_batches.append(result)
        return embeddings_batches

    def get_model_name(self) -> str:
        """
        Get the current model name

        Returns:
            str: Model name
        """
        return self.config.model

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "provider": self.config.provider.value,
            "model": self.config.model,
            "base_url": self.config.base_url,
            "timeout": self.config.timeout,
            "batch_size": self.config.batch_size,
            "max_concurrent": self.config.max_concurrent_requests,
            "encoding_format": self.config.encoding_format,
        }


# Global service instance (singleton pattern)
_global_service: Optional[VectorizeService] = None


def get_vectorize_service() -> VectorizeService:
    """Get or create the global vectorize service instance"""
    global _global_service
    if _global_service is None:
        _global_service = VectorizeService()
    return _global_service


# Utility functions
async def get_text_embedding(
    text: str, instruction: Optional[str] = None, is_query: bool = False
) -> np.ndarray:
    """Get text embedding using the global vectorize service"""
    return await get_vectorize_service().get_embedding(text, instruction, is_query)


async def get_text_embeddings(
    texts: List[str], instruction: Optional[str] = None, is_query: bool = False
) -> List[np.ndarray]:
    """Get text embeddings using the global vectorize service"""
    return await get_vectorize_service().get_embeddings(texts, instruction, is_query)


async def get_text_embeddings_batch(
    text_batches: List[List[str]],
    instruction: Optional[str] = None,
    is_query: bool = False,
) -> List[List[np.ndarray]]:
    """Get text embeddings in batches using the global vectorize service"""
    return await get_vectorize_service().get_embeddings_batch(
        text_batches, instruction, is_query
    )


async def get_text_embedding_with_usage(
    text: str, instruction: Optional[str] = None, is_query: bool = False
) -> Tuple[np.ndarray, Optional[UsageInfo]]:
    """Get text embedding with usage info using the global vectorize service"""
    return await get_vectorize_service().get_embedding_with_usage(
        text, instruction, is_query
    )

get_vectorize_service()
