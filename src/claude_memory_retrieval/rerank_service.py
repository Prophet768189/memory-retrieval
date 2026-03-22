from __future__ import annotations

import os
import json
import asyncio
import weakref
import aiohttp
from pathlib import Path
from enum import Enum
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from .logger import get_logger

logger = get_logger("rerank_service")


class RerankProvider(str, Enum):
    """Rerank service provider enumeration"""

    DEEPINFRA = "deepinfra"
    VLLM = "vllm"
    DASHSCOPE = "dashscope"


@dataclass
class RerankConfig:
    """Rerank API configuration class"""

    provider: RerankProvider = RerankProvider.DASHSCOPE
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    timeout: int = 30
    max_retries: int = 3
    batch_size: int = 10
    max_concurrent_requests: int = 5

    @staticmethod
    def _load_config_file() -> Optional[Dict[str, Any]]:
        """Load configuration from rerank_config.json file"""
        try:
            # Try to find config file in the same directory as this module
            config_path = Path(__file__).parent / "rerank_config.json"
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
        elif os.getenv("RERANK_PROVIDER"):
            provider_str = os.getenv("RERANK_PROVIDER").lower()

        if provider_str:
            try:
                self.provider = RerankProvider(provider_str)
            except ValueError:
                logger.error(
                    f"Invalid rerank provider '{provider_str}', expected one of {[p.value for p in RerankProvider]}"
                )
                raise ValueError(
                    f"Invalid rerank provider '{provider_str}', expected one of {[p.value for p in RerankProvider]}"
                )

        # Load api_key (allow empty string from config, but prefer env var)
        if not self.api_key:
            self.api_key = get_config_value("api_key", "RERANK_API_KEY", "")
            if self.provider == RerankProvider.VLLM and not self.api_key:
                self.api_key = "EMPTY"

        # Load base_url (allow empty string from config, but prefer env var)
        if not self.base_url:
            default_urls = {
                RerankProvider.DEEPINFRA: "https://api.deepinfra.com/v1/inference",
                RerankProvider.VLLM: "http://localhost:12000/score",
                RerankProvider.DASHSCOPE: "https://dashscope.aliyuncs.com/compatible-api/v1/reranks",
            }
            default_url = default_urls.get(self.provider, "http://localhost:12000/score")
            self.base_url = get_config_value("base_url", "RERANK_BASE_URL", default_url)

        # Load model
        if not self.model:
            default_model = (
                "qwen3-rerank"
                if self.provider == RerankProvider.DASHSCOPE
                else "Qwen/Qwen3-Reranker-4B"
            )
            self.model = get_config_value("model", "RERANK_MODEL", default_model)

        # Load timeout
        if self.timeout == 30:
            timeout_val = get_config_value("timeout", "RERANK_TIMEOUT", "30")
            self.timeout = int(timeout_val) if timeout_val else 30

        # Load max_retries
        if self.max_retries == 3:
            retries_val = get_config_value("max_retries", "RERANK_MAX_RETRIES", "3")
            self.max_retries = int(retries_val) if retries_val else 3

        # Load batch_size
        if self.batch_size == 10:
            batch_val = get_config_value("batch_size", "RERANK_BATCH_SIZE", "10")
            self.batch_size = int(batch_val) if batch_val else 10

        # Load max_concurrent_requests
        if self.max_concurrent_requests == 5:
            concurrent_val = get_config_value(
                "max_concurrent_requests", "RERANK_MAX_CONCURRENT", "5"
            )
            self.max_concurrent_requests = int(concurrent_val) if concurrent_val else 5


class RerankError(Exception):
    """Rerank API error exception class"""

    pass


class RerankService:
    """
    Reranking service class (supports DeepInfra, vLLM, DashScope)
    """

    def __init__(self, config: Optional[RerankConfig] = None):
        if config is None:
            config = RerankConfig()

        self.config = config
        # Per-loop session/semaphore storage: {loop_id: session/semaphore}
        self._sessions: Dict[int, aiohttp.ClientSession] = {}
        self._semaphores: Dict[int, asyncio.Semaphore] = {}

        logger.info(
            f"Initialized Rerank Service | provider={config.provider.value} | model={config.model}"
        )

    async def __aenter__(self):
        await self._ensure_session()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def _ensure_session(self):
        """Ensure session is created for the current event loop"""
        await self._get_session()

    async def _get_session(self) -> aiohttp.ClientSession:
        """
        Get or create a session for the current event loop.
        Each event loop gets its own session, avoiding cross-loop issues.
        """
        current_loop = asyncio.get_running_loop()
        loop_id = id(current_loop)

        session = self._sessions.get(loop_id)
        if session is not None and not session.closed:
            return session

        # Create a new session for this loop
        timeout = aiohttp.ClientTimeout(total=self.config.timeout)
        session = aiohttp.ClientSession(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
        )
        self._sessions[loop_id] = session

        # Register a weak-ref callback to clean up when the loop is GC'd
        def _cleanup_session(ref, lid=loop_id, s=session):
            if not s.closed:
                # Can't await here; schedule close or just mark for GC
                logger.debug(f"Event loop {lid} garbage collected, session will be cleaned up")
            self._sessions.pop(lid, None)
            self._semaphores.pop(lid, None)

        try:
            weakref.ref(current_loop, _cleanup_session)
        except TypeError:
            # Some loop implementations may not support weak references
            pass

        return session

    async def close(self):
        """Close the session for the current event loop only."""
        current_loop = asyncio.get_running_loop()
        loop_id = id(current_loop)
        session = self._sessions.pop(loop_id, None)
        if session and not session.closed:
            await session.close()

    async def close_all(self):
        """Close all sessions (call from the last active loop)."""
        for loop_id, session in list(self._sessions.items()):
            if session and not session.closed:
                try:
                    await session.close()
                except Exception as e:
                    logger.warning(f"Error closing session for loop {loop_id}: {e}")
        self._sessions.clear()
        self._semaphores.clear()

    def _get_semaphore(self) -> asyncio.Semaphore:
        """
        Get or create a Semaphore for the current event loop.
        Each event loop gets its own semaphore.
        """
        current_loop = asyncio.get_running_loop()
        loop_id = id(current_loop)
        semaphore = self._semaphores.get(loop_id)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self.config.max_concurrent_requests)
            self._semaphores[loop_id] = semaphore
        return semaphore

    async def _make_rerank_request(
        self, query: str, documents: List[str], instruction: Optional[str] = None
    ) -> Dict[str, Any]:
        if not documents:
            return {"results": []}

        # Split into batches
        batch_size = self.config.batch_size
        if batch_size <= 0:
            batch_size = 10

        batches = [
            documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
        ]

        batch_tasks = []
        for i, batch in enumerate(batches):
            start_index = i * batch_size
            batch_tasks.append(
                self._send_rerank_request_batch(query, batch, start_index, instruction)
            )

        batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)

        all_scores = []
        total_input_tokens = 0
        last_response = None

        for i, result in enumerate(batch_results):
            if isinstance(result, Exception):
                logger.error(f"Rerank batch {i} failed: {result}")
                batch_len = len(batches[i])
                all_scores.extend([-100.0] * batch_len)
                continue

            scores = result.get("scores", [])
            all_scores.extend(scores)
            total_input_tokens += result.get("input_tokens", 0)
            last_response = result

        if not last_response and not all_scores:
            pass

        combined_response = {
            "scores": all_scores,
            "input_tokens": total_input_tokens,
            "request_id": last_response.get("request_id") if last_response else None,
        }
        return self._convert_response_format(combined_response, len(documents))

    def _format_rerank_texts(
        self, query: str, documents: List[str], instruction: Optional[str] = None
    ):
        """Build Rerank request text (Qwen-Reranker general format)"""
        prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        instruction = (
            instruction
            or "Given a question and a passage, determine if the passage contains information relevant to answering the question."
        )

        formatted_query = f"{prefix}<Instruct>: {instruction}\n<Query>: {query}\n"
        formatted_docs = [f"<Document>: {doc}{suffix}" for doc in documents]

        return [formatted_query] * len(documents), formatted_docs

    async def _send_rerank_request_batch(
        self,
        query: str,
        documents: List[str],
        start_index: int,
        instruction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send request based on provider"""
        url = self.config.base_url

        if self.config.provider == RerankProvider.DASHSCOPE:
            # DashScope uses a high-level rerank API, no manual template needed
            request_data = {
                "model": self.config.model,
                "query": query,
                "documents": documents,
                "top_n": len(documents),
            }
            if instruction:
                request_data["instruct"] = instruction
        else:
            # DeepInfra / vLLM need manual Qwen-Reranker template formatting
            queries, formatted_docs = self._format_rerank_texts(
                query, documents, instruction
            )
            if self.config.provider == RerankProvider.DEEPINFRA:
                if not url.endswith(self.config.model):
                    url = f"{url}/{self.config.model}"
                request_data = {"queries": queries, "documents": formatted_docs}
            else:
                # vLLM
                request_data = {
                    "model": self.config.model,
                    "text_1": queries,
                    "text_2": formatted_docs,
                }

        semaphore = self._get_semaphore()
        async with semaphore:
            for attempt in range(self.config.max_retries):
                try:
                    # Re-acquire session on each attempt so that a fresh
                    # session is used after a connector/session failure.
                    session = await self._get_session()
                    async with session.post(url, json=request_data) as response:
                        if response.status == 200:
                            json_body = await response.json()
                            return self._parse_provider_response(json_body)
                        else:
                            error_text = await response.text()
                            logger.error(
                                f"Rerank API error ({self.config.provider.value}) {response.status}: {error_text}"
                            )
                            if attempt < self.config.max_retries - 1:
                                await asyncio.sleep(2**attempt)
                                continue
                            raise RerankError(
                                f"API failed: {response.status} - {error_text}"
                            )
                except Exception as e:
                    logger.error(
                        f"Rerank Exception ({self.config.provider.value}): {e}"
                    )
                    if attempt < self.config.max_retries - 1:
                        await asyncio.sleep(2**attempt)
                        continue
                    raise RerankError(f"Exception: {e}")

    def _parse_provider_response(self, json_body: Dict[str, Any]) -> Dict[str, Any]:
        """Parse responses from different providers into a unified format: {scores: [], input_tokens: int, ...}"""
        scores = []
        if self.config.provider == RerankProvider.DASHSCOPE:
            # DashScope returns {"results": [{"index": 0, "relevance_score": 0.98, ...}, ...]}
            if "results" in json_body:
                results = json_body["results"]
                results.sort(key=lambda x: x.get("index", 0))
                scores = [item.get("relevance_score", 0.0) for item in results]
        elif self.config.provider == RerankProvider.DEEPINFRA:
            if "results" in json_body:
                results = json_body["results"]
                results.sort(key=lambda x: x.get("index", 0))
                scores = [item.get("relevance_score", 0.0) for item in results]
            elif "scores" in json_body:
                scores = json_body["scores"]
        else:
            if "data" in json_body:
                scores = [item.get("score", 0.0) for item in json_body["data"]]
            elif "scores" in json_body:
                scores = json_body["scores"]

        usage = json_body.get("usage", {})
        input_tokens = (
            usage.get("prompt_tokens", 0)
            or usage.get("total_tokens", 0)
            or json_body.get("input_tokens", 0)
        )

        return {
            "scores": scores,
            "input_tokens": input_tokens,
            "request_id": json_body.get("id") or json_body.get("request_id"),
        }

    def _convert_response_format(
        self, combined_response: Dict[str, Any], num_documents: int
    ) -> Dict[str, Any]:
        scores = combined_response.get("scores", [])
        if len(scores) < num_documents:
            scores.extend([0.0] * (num_documents - len(scores)))
        scores = scores[:num_documents]

        indexed_scores = [(i, score) for i, score in enumerate(scores)]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for rank, (original_index, score) in enumerate(indexed_scores):
            results.append({"index": original_index, "score": score, "rank": rank})

        return {
            "results": results,
            "input_tokens": combined_response.get("input_tokens", 0),
            "request_id": combined_response.get("request_id"),
        }


# Global service instance (singleton pattern)
_global_service: Optional[RerankService] = None


def get_rerank_service() -> RerankService:
    """Get or create the global rerank service instance"""
    global _global_service
    if _global_service is None:
        _global_service = RerankService()
    return _global_service

get_rerank_service()
