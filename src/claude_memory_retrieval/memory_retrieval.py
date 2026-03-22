import asyncio
import json
import pickle
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Tuple, Callable, Awaitable
import numpy as np

from .logger import get_logger

# NLTK and BM25 imports for hybrid search
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from nltk.tokenize import word_tokenize

    _NLTK_AVAILABLE = True
except ImportError:
    _NLTK_AVAILABLE = False

try:
    from rank_bm25 import BM25Okapi

    _BM25_AVAILABLE = True
except (ImportError, ValueError):
    _BM25_AVAILABLE = False

from .vectorize_service import get_text_embedding
from .rerank_service import get_rerank_service

# Configure logging
logger = get_logger("hybrid_search")


# =============================================================================
# Helper Functions
# =============================================================================


def _ensure_nltk_data():
    """Ensure required NLTK data is downloaded."""
    if not _NLTK_AVAILABLE:
        return

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        logger.info("Downloading punkt...")
        nltk.download("punkt", quiet=True)

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        logger.info("Downloading punkt_tab...")
        nltk.download("punkt_tab", quiet=True)

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        logger.info("Downloading stopwords...")
        nltk.download("stopwords", quiet=True)

    # Verify stopwords availability
    try:
        test_stopwords = stopwords.words("english")
        if not test_stopwords:
            raise ValueError("Stopwords is empty")
    except Exception as e:
        logger.warning(f"NLTK stopwords error: {e}")
        logger.info("Re-downloading stopwords...")
        nltk.download("stopwords", quiet=False, force=True)


def _compute_maxsim_score(
    query_emb: np.ndarray, atomic_fact_embs: List[np.ndarray]
) -> float:
    """
    Compute maximum similarity between query and multiple atomic_fact embeddings (MaxSim strategy).

    Core idea of MaxSim strategy:
    - Find the single most relevant atomic_fact to the query
    - If any atomic_fact is strongly related to query, consider the entire event_log relevant
    - Avoid score dilution by irrelevant facts
    - Suitable for memory retrieval where users typically focus on one aspect

    Optimization: use vectorized matrix operations for 2-3x speed boost.

    Args:
        query_emb: Query embedding vector (1D numpy array)
        atomic_fact_embs: List of atomic_fact embedding vectors

    Returns:
        Maximum similarity score (float, range [-1, 1], typically [0, 1])
    """
    if not atomic_fact_embs:
        return 0.0

    query_norm = np.linalg.norm(query_emb)
    if query_norm == 0:
        return 0.0

    # Optimization: use matrix operations instead of loops (2-3x speedup)
    try:
        # Convert list to matrix: shape = (n_facts, embedding_dim)
        fact_matrix = np.array(atomic_fact_embs)

        # Batch compute norms for all facts
        fact_norms = np.linalg.norm(fact_matrix, axis=1)

        # Filter zero vectors
        valid_mask = fact_norms > 0
        if not np.any(valid_mask):
            return 0.0

        # Vectorized computation of all similarities
        dot_products = np.dot(fact_matrix[valid_mask], query_emb)
        sims = dot_products / (query_norm * fact_norms[valid_mask])

        # Return maximum similarity
        return float(np.max(sims))

    except Exception:
        # Fall back to loop method (compatibility guarantee)
        similarities = []
        for fact_emb in atomic_fact_embs:
            fact_norm = np.linalg.norm(fact_emb)
            if fact_norm == 0:
                continue
            sim = np.dot(query_emb, fact_emb) / (query_norm * fact_norm)
            similarities.append(sim)
        return max(similarities) if similarities else 0.0


def _tokenize(text: str, stemmer, stop_words: set) -> List[str]:
    """
    NLTK-based tokenization with stemming and stopword removal.
    This must be identical to the tokenization used during indexing.
    """
    if not text:
        return []

    if not _NLTK_AVAILABLE:
        logger.error("NLTK not available for tokenization")
        return []

    tokens = word_tokenize(text.lower())

    processed_tokens = [
        stemmer.stem(token)
        for token in tokens
        if token.isalpha() and len(token) >= 2 and token not in stop_words
    ]

    return processed_tokens


# =============================================================================
# Search Functions
# =============================================================================


def _search_with_bm25_index(
    query: str, bm25, docs: List[dict], top_n: int = 5
) -> List[Tuple[dict, float]]:
    """
    Performs BM25 search using a pre-loaded index.

    Args:
        query: Query text
        bm25: Pre-built BM25 index (BM25Okapi instance)
        docs: Document list
        top_n: Number of results to return

    Returns:
        List of (doc, score) tuples sorted by score descending
    """
    if not _BM25_AVAILABLE or not _NLTK_AVAILABLE:
        logger.error("BM25 or NLTK not available")
        return []

    _ensure_nltk_data()
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words("english"))
    tokenized_query = _tokenize(query, stemmer, stop_words)

    if not tokenized_query:
        logger.warning("Query is empty after tokenization.")
        return []

    doc_scores = bm25.get_scores(tokenized_query)
    results_with_scores = list(zip(docs, doc_scores))
    sorted_results = sorted(results_with_scores, key=lambda x: x[1], reverse=True)
    return sorted_results[:top_n]


def _reciprocal_rank_fusion(
    emb_results: List[Tuple[dict, float]],
    bm25_results: List[Tuple[dict, float]],
    k: int = 60,
) -> List[Tuple[dict, float]]:
    """
    Fuse Embedding and BM25 retrieval results using RRF (Reciprocal Rank Fusion).

    RRF is a normalization-free fusion strategy sensitive to ranking position.
    Formula: RRF_score(doc) = Σ(1 / (k + rank_i))

    Advantages:
    1. No need to normalize scores (Embedding and BM25 have different score ranges)
    2. Simple and effective, widely validated in industry (Elasticsearch, etc.)
    3. More sensitive to top results (high ranks contribute more)
    4. No parameter tuning needed (k=60 is empirically optimal)

    Args:
        emb_results: Embedding retrieval results [(doc, score), ...]
        bm25_results: BM25 retrieval results [(doc, score), ...]
        k: RRF constant, typically 60 (empirical value)

    Returns:
        Fused results [(doc, rrf_score), ...], sorted by RRF score descending
    """
    doc_rrf_scores = {}  # {event_id: rrf_score}
    doc_map = {}  # {event_id: doc}

    # Process Embedding retrieval results
    for rank, (doc, score) in enumerate(emb_results, start=1):
        doc_id = doc.get("event_id", id(doc))  # Prefer event_id, fall back to id()
        if doc_id not in doc_map:
            doc_map[doc_id] = doc
        doc_rrf_scores[doc_id] = doc_rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    # Process BM25 retrieval results
    for rank, (doc, score) in enumerate(bm25_results, start=1):
        doc_id = doc.get("event_id", id(doc))  # Prefer event_id, fall back to id()
        if doc_id not in doc_map:
            doc_map[doc_id] = doc
        doc_rrf_scores[doc_id] = doc_rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    # Sort by RRF score
    sorted_docs = sorted(doc_rrf_scores.items(), key=lambda x: x[1], reverse=True)

    # Convert back to (doc, score) format
    fused_results = [(doc_map[doc_id], rrf_score) for doc_id, rrf_score in sorted_docs]

    return fused_results


async def _search_with_emb_index(
    query: str,
    emb_index: List[dict],
    get_embedding_fn: Union[
        Callable[[str], np.ndarray], Callable[[str], Awaitable[np.ndarray]]
    ],
    top_n: int = 5,
) -> List[Tuple[dict, float]]:
    """
    Execute embedding retrieval using MaxSim strategy.

    For documents containing atomic_facts:
    - Calculate similarity between query and each atomic_fact
    - Take maximum similarity as document score (MaxSim strategy)

    For traditional documents:
    - Fall back to using subject/summary/episode fields
    - Take maximum similarity among these fields

    Args:
        query: Query text
        emb_index: Pre-built embedding index (list of dicts with 'doc' and 'embeddings' keys)
        get_embedding_fn: Async function to get text embedding: async (text: str) -> np.ndarray
        top_n: Number of results to return

    Returns:
        Sorted (document, score) list
    """
    # Get query embedding
    if asyncio.iscoroutinefunction(get_embedding_fn):
        query_vec = np.array(await get_embedding_fn(query))
    else:
        query_vec = np.array(get_embedding_fn(query))

    query_norm = np.linalg.norm(query_vec)

    # If query vector is zero, return empty result
    if query_norm == 0:
        return []

    # Store MaxSim score for each document
    doc_scores = []

    for item in emb_index:
        doc = item.get("doc")
        embeddings = item.get("embeddings", {})

        if not embeddings:
            continue

        # Prefer atomic_facts (MaxSim strategy)
        if "atomic_facts" in embeddings:
            atomic_fact_embs = embeddings["atomic_facts"]
            if atomic_fact_embs:
                # Use MaxSim to compute score
                score = _compute_maxsim_score(query_vec, atomic_fact_embs)
                doc_scores.append((doc, score))
                continue

        # Fall back to traditional fields (maintain backward compatibility)
        # For traditional fields, also use MaxSim strategy (take maximum)
        field_scores = []
        for field in ["subject", "summary", "episode"]:
            if field in embeddings:
                field_emb = embeddings[field]
                field_norm = np.linalg.norm(field_emb)

                if field_norm > 0:
                    sim = np.dot(query_vec, field_emb) / (query_norm * field_norm)
                    field_scores.append(sim)

        if field_scores:
            score = max(field_scores)
            doc_scores.append((doc, score))

    if not doc_scores:
        return []

    # Sort by score descending and return Top-N
    sorted_results = sorted(doc_scores, key=lambda x: x[1], reverse=True)
    return sorted_results[:top_n]


async def _hybrid_search_with_rrf(
    query: str,
    emb_index,
    bm25,
    docs,
    get_embedding_fn: Union[
        Callable[[str], np.ndarray], Callable[[str], Awaitable[np.ndarray]]
    ],
    top_n: int = 40,
    emb_candidates: int = 50,
    bm25_candidates: int = 50,
    rrf_k: int = 60,
) -> Dict[str, Any]:
    """
    Fuse Embedding and BM25 retrieval results using RRF (hybrid retrieval).

    Execution flow:
    1. Execute Embedding (MaxSim) and BM25 retrieval in parallel
    2. Each method recalls top-N candidate documents
    3. Fuse two result sets using RRF
    4. Return fused Top-N documents

    Why use hybrid retrieval:
    - Embedding: good at semantic matching, but weak on rare words and exact matching
    - BM25: good at exact matching and rare words, but weak semantic understanding
    - RRF fusion: combines advantages of both, improves recall rate by 15-20%

    Args:
        query: User query
        emb_index: Embedding index (list of dicts with 'doc' and 'embeddings' keys)
        bm25: BM25 index (BM25Okapi instance)
        docs: Document list (for BM25)
        get_embedding_fn: Async function to get text embedding: async (text: str) -> np.ndarray
        top_n: Final number of results to return (default 40)
        emb_candidates: Number of Embedding retrieval candidates (default 50)
        bm25_candidates: Number of BM25 retrieval candidates (default 50)
        rrf_k: RRF parameter k (default 60, empirically optimal)

    Returns:
        Dict with 'success', 'results' (list of (doc, score) tuples), and optional 'error'
    """
    if not _BM25_AVAILABLE or not _NLTK_AVAILABLE:
        return {
            "success": False,
            "error": "BM25 or NLTK not available. Install with: pip install rank-bm25 nltk",
            "results": [],
        }

    try:
        # Execute Embedding and BM25 retrieval in parallel (improve efficiency)
        emb_task = _search_with_emb_index(
            query, emb_index, get_embedding_fn, top_n=emb_candidates
        )
        bm25_task = asyncio.to_thread(
            _search_with_bm25_index, query, bm25, docs, bm25_candidates
        )

        # Wait for both retrieval tasks to complete
        emb_results, bm25_results = await asyncio.gather(emb_task, bm25_task)

        # If one retrieval result is empty, return the other
        if not emb_results or not bm25_results:
            return {
                "success": False,
                "error": "Embedding or BM25 search returned no results",
            }

        # Use RRF to fuse two retrieval results
        fused_results = _reciprocal_rank_fusion(emb_results, bm25_results, k=rrf_k)

        # Print fusion statistics (for debugging)
        logger.info(
            f"Hybrid search: Emb={len(emb_results)}, BM25={len(bm25_results)}, Fused={len(fused_results)}, Returning top-{top_n}"
        )

        return {"success": True, "results": fused_results[:top_n]}

    except Exception as e:
        logger.error(f"Hybrid search error: {e}")
        return {"success": False, "error": f"Hybrid search failed: {str(e)}"}


# =============================================================================
# Reranker Function
# =============================================================================


async def _reranker_search(
    query: str,
    results: List[Tuple[dict, float]],
    top_n: int = 20,
    reranker_instruction: Optional[str] = None,
    batch_size: int = 10,
    max_retries: int = 3,
    retry_delay: float = 2.0,
    timeout: float = 30.0,
    fallback_threshold: float = 0.3,
    max_concurrent: int = 2,
) -> Dict[str, Any]:
    """
    Rerank retrieval results using reranker model (supports batch concurrent processing + enhanced stability).

    For documents containing event_log:
    - Format as multi-line text: time + each atomic_fact on separate line
    - Example:
      2024-10-31 14:30:00
      User likes Sichuan cuisine
      User's favorite Sichuan dish is Mapo Tofu
      User dislikes overly spicy dishes

    For traditional documents:
    - Fall back to using episode field

    Optimization strategy (stability first):
    - Process documents in batches (batch_size per batch)
    - Serial batch processing (avoid API rate limiting)
    - Each batch supports retry and exponential backoff
    - Auto-downgrade to original ranking when success rate too low
    - Single batch timeout protection

    Args:
        query: User query
        results: Initial retrieval results (from embedding or BM25)
        top_n: Number of results to return (default 20)
        reranker_instruction: Reranker instruction
        batch_size: Number of documents per batch (default 10)
        max_retries: Maximum retry attempts per batch (default 3)
        retry_delay: Base retry delay in seconds (default 2.0, exponential backoff)
        timeout: Single batch timeout in seconds (default 30)
        fallback_threshold: Fallback when success rate below this value (default 0.3)
        max_concurrent: Maximum number of concurrent batches (default 2)

    Returns:
        Dict with 'success', 'results' (list of (doc, score) tuples), and optional 'error'
    """
    if not results:
        return {
            "success": False,
            "error": "No results provided for reranking",
            "results": [],
        }

    # Step 1: Format documents
    docs_with_episode = []
    doc_texts = []
    original_indices = []  # Record original indices for restoration

    for idx, (doc, score) in enumerate(results):
        # Prefer using event_log to format text (if exists)
        if doc.get("event_log") and doc["event_log"].get("atomic_fact"):
            event_log = doc["event_log"]
            time_str = event_log.get("time", "")
            atomic_facts = event_log.get("atomic_fact", [])

            if isinstance(atomic_facts, list) and atomic_facts:
                # Format as multi-line text (time + each atomic_fact on separate line)
                formatted_lines = []
                if time_str:
                    formatted_lines.append(time_str)

                # Fix: compatible with both formats (string / dict)
                for fact in atomic_facts:
                    if isinstance(fact, dict) and "fact" in fact:
                        # New format: {"fact": "...", "embedding": [...]}
                        formatted_lines.append(fact["fact"])
                    elif isinstance(fact, str):
                        # Old format: pure string
                        formatted_lines.append(fact)

                formatted_text = "\n".join(formatted_lines)

                docs_with_episode.append(doc)
                doc_texts.append(formatted_text)
                original_indices.append(idx)
                continue

        # Fall back to original episode field (maintain backward compatibility)
        if episode_text := doc.get("episode"):
            docs_with_episode.append(doc)
            doc_texts.append(episode_text)
            original_indices.append(idx)

    if not doc_texts:
        return {
            "success": False,
            "error": "No valid documents found for reranking",
            "results": [],
        }
    
    print(f"Reranking query: {query}")
    print(f"Reranking {len(doc_texts)} documents in batches of {batch_size}...")
    print(f"Reranking instruction: {reranker_instruction}")

    # Step 2: Batch processing (serial + retry + fallback)
    reranker = get_rerank_service()
    # Split documents into batches, batch_size per batch
    batches = []
    for i in range(0, len(doc_texts), batch_size):
        batch = doc_texts[i : i + batch_size]
        batches.append((i, batch))  # Save start index and batch data

    print(f"Split into {len(batches)} batches for serial reranking")

    # Process single batch (with retry + timeout + exponential backoff)
    async def process_batch_with_retry(start_idx: int, batch_texts: List[str]):
        """Process single batch (with retry and timeout)."""
        for attempt in range(max_retries):
            try:
                # Add timeout protection
                batch_results = await asyncio.wait_for(
                    reranker._make_rerank_request(
                        query, batch_texts, instruction=reranker_instruction
                    ),
                    timeout=timeout,
                )

                # Adjust indices: map batch-internal indices back to global indices
                for item in batch_results["results"]:
                    item["global_index"] = start_idx + item["index"]

                if attempt > 0:
                    print(
                        f"  ✓ Batch at {start_idx} succeeded on attempt {attempt + 1}"
                    )
                return batch_results["results"]

            except asyncio.TimeoutError:
                if attempt < max_retries - 1:
                    wait_time = retry_delay * (
                        2**attempt
                    )  # Exponential backoff: 2s, 4s, 8s
                    print(
                        f"  ⏱️  Batch at {start_idx} timeout (attempt {attempt + 1}), retrying in {wait_time:.1f}s"
                    )
                    await asyncio.sleep(wait_time)
                else:
                    print(
                        f"  ❌ Batch at {start_idx} timeout after {max_retries} attempts"
                    )
                    return []

            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = retry_delay * (2**attempt)
                    print(
                        f"  ⚠️  Batch at {start_idx} failed (attempt {attempt + 1}), retrying in {wait_time:.1f}s: {e}"
                    )
                    await asyncio.sleep(wait_time)
                else:
                    print(
                        f"  ❌ Batch at {start_idx} failed after {max_retries} attempts: {e}"
                    )
                    return []

    # Controlled concurrent processing (conservative concurrency strategy)

    batch_results_list = []
    successful_batches = 0

    # Process in groups, max max_concurrent batches concurrently per group
    for group_start in range(0, len(batches), max_concurrent):
        group_batches = batches[group_start : group_start + max_concurrent]

        print(
            f"  Processing batch group {group_start // max_concurrent + 1} ({len(group_batches)} batches in parallel)..."
        )

        # Process all batches in current group concurrently
        tasks = [
            process_batch_with_retry(start_idx, batch)
            for start_idx, batch in group_batches
        ]
        group_results = await asyncio.gather(*tasks, return_exceptions=True)

        # Count successful batches
        for result in group_results:
            if isinstance(result, list) and result:
                batch_results_list.append(result)
                successful_batches += 1
            else:
                batch_results_list.append([])

        # Inter-group delay (further reduced, aggressive acceleration)
        if group_start + max_concurrent < len(batches):
            await asyncio.sleep(
                0.3
            )  # Inter-group 0.3s interval (reduced from 0.8s)

    # Step 3: Merge all batch results + fallback strategy
    all_rerank_results = []
    for batch_results in batch_results_list:
        all_rerank_results.extend(batch_results)

    # Calculate success rate
    success_rate = successful_batches / len(batches) if batches else 0.0
    print(
        f"Reranker success rate: {success_rate:.1%} ({successful_batches}/{len(batches)} batches)"
    )

    # Fallback strategy 1: Complete failure
    if not all_rerank_results:
        logger.warning(
            "⚠️ Warning: All reranker batches failed, using original ranking as fallback"
        )
        return {"success": True, "results": results[:top_n]}

    # Fallback strategy 2: Success rate too low
    if success_rate < fallback_threshold:
        logger.warning(
            f"⚠️ Warning: Reranker success rate too low ({success_rate:.1%} < {fallback_threshold:.1%}), using original ranking"
        )
        return {"success": True, "results": results[:top_n]}

    logger.info(f"Reranking complete: {len(all_rerank_results)} documents scored")

    # Step 4: Sort by reranker score and return Top-N
    sorted_results = sorted(all_rerank_results, key=lambda x: x["score"], reverse=True)[
        :top_n
    ]

    # Map back to original documents
    final_results = [
        (results[original_indices[item["global_index"]]][0], item["score"])
        for item in sorted_results
    ]

    return {"success": True, "results": final_results}


# =============================================================================
# Preloaded Data for Hybrid Search
# =============================================================================

# Cache for conversation-specific data: {conv_id: {"emb_index": ..., "bm25": ..., "docs": ...}}
_conv_data_cache: Dict[str, Dict[str, Any]] = {}

# Base directories for index files (folder paths)
_emb_index_dir: Optional[str] = None
_bm25_index_dir: Optional[str] = None
_memcells_dir: Optional[str] = None

# Thread-local storage for current conversation id
_current_conv_id = threading.local()

# Thread-local storage for speaker names
_current_speaker_a = threading.local()
_current_speaker_b = threading.local()

# Lock for protecting global preloaded data access in multi-threaded scenarios
_preloaded_data_lock = threading.Lock()

# Memory Retrieval Config
_memory_retrieval_config: Optional[Dict[str, Any]] = None

# Global flag to control whether reranker is enabled
_use_reranker: bool = False


def clear_cache():
    global _conv_data_cache
    _conv_data_cache.clear()


def init_memory_retrieval_data(
    emb_index_path: Optional[str] = None,
    bm25_index_path: Optional[str] = None,
    memcells_dir: Optional[str] = None,
):
    """
    Initialize memory retrieval data directories.

    Thread-safe: Uses lock to protect global variable access.

    Args:
        emb_index_path: Path to folder containing embedding index pkl files (e.g., embedding_index_conv_{id}.pkl)
        bm25_index_path: Path to folder containing BM25 index pkl files (e.g., bm25_index_conv_{id}.pkl)
        memcells_dir: Path to folder containing memcell JSON files (e.g., memcell_list_conv_{id}.json)
    """
    global \
        _emb_index_dir, \
        _bm25_index_dir, \
        _memcells_dir, \
        _memory_retrieval_config

    # Store directory paths
    if emb_index_path:
        emb_index_dir_obj = Path(emb_index_path)
        if not emb_index_dir_obj.exists() or not emb_index_dir_obj.is_dir():
            raise FileNotFoundError(
                f"Embedding index directory not found at {emb_index_path}"
            )
        _emb_index_dir = str(emb_index_dir_obj)
        logger.info(f"✅ Set embedding index directory: {_emb_index_dir}")
    else:
        _emb_index_dir = None

    if bm25_index_path:
        bm25_index_dir_obj = Path(bm25_index_path)
        if not bm25_index_dir_obj.exists() or not bm25_index_dir_obj.is_dir():
            raise FileNotFoundError(
                f"BM25 index directory not found at {bm25_index_path}"
            )
        _bm25_index_dir = str(bm25_index_dir_obj)
        logger.info(f"✅ Set BM25 index directory: {_bm25_index_dir}")
    else:
        _bm25_index_dir = None

    if memcells_dir:
        memcells_dir_obj = Path(memcells_dir)
        if not memcells_dir_obj.exists() or not memcells_dir_obj.is_dir():
            raise FileNotFoundError(f"Memcells directory not found at {memcells_dir}")
        _memcells_dir = str(memcells_dir_obj)
        logger.info(f"✅ Set memcells directory: {_memcells_dir}")
    else:
        _memcells_dir = None

    # Load memory retrieval config from memory_config.json
    try:
        config_path = Path(__file__).parent / "memory_config.json"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                _memory_retrieval_config = json.load(f)
                logger.info(f"✅ Loaded memory retrieval config from {config_path}")
        else:
            raise FileNotFoundError(
                f"Memory retrieval config file not found at {config_path}"
            )
    except Exception as e:
        raise Exception(f"Failed to load memory retrieval config: {e}")

    logger.info("✅ Memory retrieval data directories initialized")


def load_hybrid_search_data_for_conv(conv_id: str) -> bool:
    """
    Load hybrid search data for a specific conversation id.
    Uses cache to avoid reloading the same conversation data.

    Thread-safe: Uses lock to protect global variable access.

    Args:
        conv_id: Conversation id (numeric string, not starting with 0)

    Returns:
        True if data loaded successfully, False otherwise
    """
    global _conv_data_cache, _emb_index_dir, _bm25_index_dir, _memcells_dir, _preloaded_data_lock

    if not _NLTK_AVAILABLE or not _BM25_AVAILABLE:
        logger.error("BM25 or NLTK not available, run pip install rank-bm25 nltk")
        return False

    # Check cache first (read-only operation, but use lock for consistency)
    with _preloaded_data_lock:
        if conv_id in _conv_data_cache:
            cached_data = _conv_data_cache[conv_id]
            # Verify all required data is present
            if (
                cached_data.get("emb_index") is not None
                and cached_data.get("bm25") is not None
                and cached_data.get("docs") is not None
                and cached_data.get("memcell") is not None
            ):
                logger.debug(f"✅ Using cached data for conversation {conv_id}")
                return True
            else:
                logger.warning(
                    f"Cached data for conversation {conv_id} is incomplete, reloading..."
                )

    # Load data for this conversation (file I/O operations don't need lock)
    emb_index = None
    bm25 = None
    docs = None
    memcell_map = {}

    # Load embedding index
    if _emb_index_dir:
        emb_file = Path(_emb_index_dir) / f"embedding_index_{conv_id}.pkl"
        if emb_file.exists():
            logger.info(f"Loading embedding index from {emb_file}")
            with open(emb_file, "rb") as f:
                emb_index = pickle.load(f)
            logger.info(
                f"✅ Loaded embedding index for conv {conv_id} with {len(emb_index)} items"
            )
        else:
            logger.warning(f"Embedding index file not found: {emb_file}")
    else:
        logger.warning("Embedding index directory not set")

    # Load BM25 index
    if _bm25_index_dir:
        bm25_file = Path(_bm25_index_dir) / f"bm25_index_{conv_id}.pkl"
        if bm25_file.exists():
            logger.info(f"Loading BM25 index from {bm25_file}")
            with open(bm25_file, "rb") as f:
                index_data = pickle.load(f)
            bm25 = index_data["bm25"]
            docs = index_data["docs"]
            logger.info(
                f"✅ Loaded BM25 index for conv {conv_id} with {len(docs)} documents"
            )
        else:
            logger.warning(f"BM25 index file not found: {bm25_file}")
    else:
        logger.warning("BM25 index directory not set")
    
    if _memcells_dir:
        memcell_file = Path(_memcells_dir) / f"memcell_list_{conv_id}.json"
        if memcell_file.exists():
            logger.info(f"Loading Memcell from {memcell_file}")
            with open(memcell_file, "r", encoding="utf-8") as f:
                memcells = json.load(f)
            # Build event_id -> memcell mapping
            for memcell in memcells:
                event_id = memcell.get("event_id")
                if event_id:
                    memcell_map[event_id] = memcell
        else:
            logger.warning(f"Memcell file not found: {memcell_file}")
    else:
        logger.warning("Memcell directory not set")

    # Check if all required data is loaded (all must be non-None)
    if emb_index is None or bm25 is None or docs is None or not memcell_map:
        missing = []
        if emb_index is None:
            missing.append("emb_index")
        if bm25 is None:
            missing.append("bm25")
        if docs is None:
            missing.append("docs")
        if not memcell_map:
            missing.append("memcell")
        logger.error(
            f"Failed to load required data for conversation {conv_id}. Missing: {', '.join(missing)}"
        )
        return False

    # Cache the loaded data atomically
    with _preloaded_data_lock:
        _conv_data_cache[conv_id] = {"emb_index": emb_index, "bm25": bm25, "docs": docs, "memcell": memcell_map}

    logger.info(f"✅ Loaded and cached data for conversation {conv_id}")
    return True


def set_use_reranker(use_reranker: bool = False):
    """Set whether to use reranker for memory retrieval."""
    global _use_reranker
    _use_reranker = use_reranker
    logger.info(f"Reranker {'enabled' if use_reranker else 'disabled'}")


def set_current_conv_id(conv_id: Optional[str] = None):
    """Set the current conversation id for this thread."""
    _current_conv_id.value = conv_id or None


def _get_current_conv_id() -> Optional[str]:
    """Get the current conversation id for this thread."""
    return getattr(_current_conv_id, "value", None)


def set_current_speakers(
    speaker_a: Optional[str] = None, speaker_b: Optional[str] = None
):
    """Set the current speaker names for this thread."""
    _current_speaker_a.value = speaker_a or None
    _current_speaker_b.value = speaker_b or None


def _get_current_speakers() -> Tuple[Optional[str], Optional[str]]:
    """Get the current speaker names for this thread."""
    speaker_a = getattr(_current_speaker_a, "value", None)
    speaker_b = getattr(_current_speaker_b, "value", None)
    return speaker_a, speaker_b


# =============================================================================
# Context Building Functions (for Model Input)
# =============================================================================

# Context building template
_CONTEXT_TEMPLATE = """Episodes memories for conversation between {speaker_1} and {speaker_2}:

    {speaker_memories}
"""


def _build_context_from_event_ids(
    event_ids: List[str],
    memcell_map: Dict[str, dict],
    speaker_a: str,
    speaker_b: str,
    top_k: int = 10,
    max_tokens: Optional[int] = None,
    tokenizer_name: Optional[str] = None,
) -> str:
    """
    Extract corresponding episode memory from memcell_map based on event_ids and build context.

    Args:
        event_ids: Retrieved event_ids list (sorted by relevance)
        memcell_map: Mapping of event_id -> memcell
        speaker_a: Speaker A
        speaker_b: Speaker B
        top_k: Select top k event_ids (default 10)
        max_tokens: Maximum total context token count (None means no limit)
        tokenizer_name: Tokenizer model name for tiktoken (e.g. "gpt-4")

    Returns:
        Formatted context string
    """
    # Initialize tokenizer if token limit is set
    encoder = None
    if max_tokens is not None and max_tokens > 0:
        try:
            import tiktoken
            try:
                encoder = tiktoken.encoding_for_model(tokenizer_name or "gpt-4")
            except KeyError:
                encoder = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            logger.warning("tiktoken not installed, skipping token limit enforcement")

    # Select top-k event_ids
    selected_event_ids = event_ids[:top_k]

    # Build template prefix to account for its tokens
    template_prefix = _CONTEXT_TEMPLATE.format(
        speaker_1=speaker_a,
        speaker_2=speaker_b,
        speaker_memories="",
    )
    current_tokens = 0
    if encoder is not None:
        current_tokens = len(encoder.encode(template_prefix))

    # Extract corresponding episode memory from memcell_map
    retrieved_docs_text = []
    for event_id in selected_event_ids:
        memcell = memcell_map.get(event_id)
        if not memcell:
            # Cannot find corresponding memcell, skip
            logger.debug(f"Memcell not found for event_id: {event_id}")
            continue

        subject = memcell.get("subject", "N/A")
        episode = memcell.get("episode", "N/A")
        doc_text = f"{subject}: {episode}\n---"

        # Check token limit before adding this document
        if encoder is not None and max_tokens is not None:
            doc_tokens = len(encoder.encode(doc_text))
            if current_tokens + doc_tokens > max_tokens:
                logger.info(
                    f"Context token limit reached ({current_tokens}/{max_tokens}), "
                    f"stopping at {len(retrieved_docs_text)} documents"
                )
                break
            current_tokens += doc_tokens

        retrieved_docs_text.append(doc_text)

    # Concatenate all documents
    speaker_memories = "\n\n".join(retrieved_docs_text)

    # Format final context using template
    context = _CONTEXT_TEMPLATE.format(
        speaker_1=speaker_a,
        speaker_2=speaker_b,
        speaker_memories=speaker_memories,
    )

    return context


# =============================================================================
# Memory Retrieval Function
# =============================================================================


async def memory_retrieval(query: str) -> Dict[str, Any]:
    global \
        _preloaded_data_lock, \
        _conv_data_cache, \
        _memory_retrieval_config, \
        _use_reranker

    assert _memory_retrieval_config is not None, "_memory_retrieval_config is not set"

    # Get conversation id from thread-local storage
    conv_id = _get_current_conv_id()

    if not conv_id:
        return {
            "success": False,
            "error": "Conversation id not set. Please call set_current_conv_id() first.",
            "results": [],
        }

    # Get speaker names from thread-local storage, use defaults if not set
    speaker_a, speaker_b = _get_current_speakers()
    if speaker_a is None:
        speaker_a = "Speaker A"
    if speaker_b is None:
        speaker_b = "Speaker B"
    top_k = _memory_retrieval_config[
        "response_top_k"
    ]  # Number of top event_ids to use for context building

    # Step 1: Load hybrid search data and perform search
    # If we have conv_id, ensure data is loaded for this conversation
    if not load_hybrid_search_data_for_conv(conv_id):
        return {
            "success": False,
            "error": f"Failed to load hybrid search data for conversation {conv_id}",
            "results": [],
        }

    # Read data for current thread's conv_id from cache (thread-safe)
    with _preloaded_data_lock:
        if conv_id not in _conv_data_cache:
            return {
                "success": False,
                "error": f"Data not found in cache for conversation {conv_id}",
            }

        cached_data = _conv_data_cache[conv_id]
        emb_index = cached_data["emb_index"]
        bm25 = cached_data["bm25"]
        docs = cached_data["docs"]
        memcell_map = cached_data["memcell"]

    if emb_index is None or bm25 is None or docs is None or not memcell_map:
        return {
            "success": False,
            "error": "Hybrid search data not initialized. Please call init_hybrid_search_data() first and set conversation id.",
            "results": [],
        }

    # Perform hybrid search
    search_result = await _hybrid_search_with_rrf(
        query=query,
        emb_index=emb_index,
        bm25=bm25,
        docs=docs,
        get_embedding_fn=get_text_embedding,
        top_n=_memory_retrieval_config["emb_recall_top_n"],
        emb_candidates=_memory_retrieval_config["hybrid_emb_candidates"],
        bm25_candidates=_memory_retrieval_config["hybrid_bm25_candidates"],
        rrf_k=_memory_retrieval_config["hybrid_rrf_k"],
    )

    if not search_result.get("success", False) or not search_result.get("results", []):
        return {
            "success": False,
            "error": search_result.get("error", "Search failed"),
            "results": [],
        }

    # Step 2: Reranker to get the top-k event_ids (if enabled)
    if _use_reranker:
        top_result = await _reranker_search(
            query=query,
            results=search_result["results"],
            top_n=_memory_retrieval_config["reranker_top_n"],
            reranker_instruction=_memory_retrieval_config["reranker_instruction"],
            batch_size=_memory_retrieval_config["reranker_batch_size"],
            max_retries=_memory_retrieval_config["reranker_max_retries"],
            retry_delay=_memory_retrieval_config["reranker_retry_delay"],
            timeout=_memory_retrieval_config["reranker_timeout"],
            fallback_threshold=_memory_retrieval_config["reranker_fallback_threshold"],
            max_concurrent=_memory_retrieval_config["reranker_concurrent_batches"],
        )

        if not top_result.get("success", False) or not top_result.get("results", []):
            return {
                "success": False,
                "error": top_result.get("error", "Reranker search failed"),
                "results": [],
            }

        # Extract event_ids from reranked search results
        results = top_result["results"]
    else:
        # Skip reranker, use hybrid search results directly
        results = search_result["results"]

    # Step 3: Extract event_ids from search results
    event_ids = []
    for doc, score in results:
        event_id = doc.get("event_id")
        if event_id:
            event_ids.append(event_id)

    if not event_ids:
        return {
            "success": False,
            "error": "No event_ids found in search results",
            "results": [],
        }

    # Step 4: Build context from event_ids
    context = _build_context_from_event_ids(
        event_ids=event_ids,
        memcell_map=memcell_map,
        speaker_a=speaker_a,
        speaker_b=speaker_b,
        top_k=top_k,
        max_tokens=_memory_retrieval_config.get("context_max_tokens"),
        tokenizer_name=_memory_retrieval_config.get("context_tokenizer"),
    )

    # Check if we actually found any memcells (context should contain actual memory content)
    found_memcells = any(memcell_map.get(eid) for eid in event_ids[:top_k])
    if not found_memcells:
        return {
            "success": False,
            "error": f"No memcells found for any of the top-{top_k} event_ids in conversation {conv_id}",
            "results": [],
        }

    return {"success": True, "results": context}
