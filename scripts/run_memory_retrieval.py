#!/usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
from pathlib import Path

DEFAULT_MEMORY_ROOT = Path("/opt/memory")
DEFAULT_EMB_INDEX_PATH = DEFAULT_MEMORY_ROOT / "vectors"
DEFAULT_BM25_INDEX_PATH = DEFAULT_MEMORY_ROOT / "bm25_index"
DEFAULT_MEMCELLS_DIR = DEFAULT_MEMORY_ROOT / "memcells"


def _str_to_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def _emit_json(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False))
    sys.stdout.write("\n")
    sys.stdout.flush()


def _is_skill_root(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "scripts" / "run_memory_retrieval.py").exists()
        and (path / "src" / "claude_memory_retrieval" / "memory_retrieval.py").exists()
        and (path / "src" / "claude_memory_retrieval" / "logger.py").exists()
    )


def _discover_skill_root() -> Path:
    candidates: list[Path] = []

    cwd = Path.cwd().resolve()
    candidates.append(cwd)
    candidates.extend(cwd.parents)

    script_path = Path(__file__).resolve()
    candidates.extend(script_path.parents)

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if _is_skill_root(candidate):
            return candidate

    raise FileNotFoundError(
        "Failed to locate the skill root containing src/claude_memory_retrieval."
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-shot wrapper for self-contained memory_retrieval"
    )
    parser.add_argument("--conv-id", required=True, help="Conversation id, e.g. conv_0001")
    parser.add_argument("--query", required=True, help="Retrieval query")
    parser.add_argument(
        "--emb-index-path",
        default=os.getenv("MEMORY_RETRIEVAL_EMB_INDEX_PATH", str(DEFAULT_EMB_INDEX_PATH)),
        help="Embedding index directory. Defaults to env MEMORY_RETRIEVAL_EMB_INDEX_PATH or /opt/memory/vectors",
    )
    parser.add_argument(
        "--bm25-index-path",
        default=os.getenv("MEMORY_RETRIEVAL_BM25_INDEX_PATH", str(DEFAULT_BM25_INDEX_PATH)),
        help="BM25 index directory. Defaults to env MEMORY_RETRIEVAL_BM25_INDEX_PATH or /opt/memory/bm25_index",
    )
    parser.add_argument(
        "--memcells-dir",
        default=os.getenv("MEMORY_RETRIEVAL_MEMCELLS_DIR", str(DEFAULT_MEMCELLS_DIR)),
        help="Memcells directory. Defaults to env MEMORY_RETRIEVAL_MEMCELLS_DIR or /opt/memory/memcells",
    )
    parser.add_argument("--speaker-a", default=None, help="Optional speaker A name")
    parser.add_argument("--speaker-b", default=None, help="Optional speaker B name")
    parser.add_argument(
        "--use-reranker",
        type=_str_to_bool,
        default=_str_to_bool(os.getenv("MEMORY_RETRIEVAL_USE_RERANKER", "true")),
        help="Whether to enable reranker. Defaults to env MEMORY_RETRIEVAL_USE_RERANKER or true.",
    )
    parser.add_argument(
        "--env-file",
        default=os.getenv("MEMORY_RETRIEVAL_ENV_FILE"),
        help="Optional .env file path for embedding or reranker credentials. Defaults to env MEMORY_RETRIEVAL_ENV_FILE.",
    )
    return parser.parse_args()


async def _cleanup_services(vectorize_service, rerank_service) -> None:
    close_tasks = []

    if hasattr(vectorize_service, "close"):
        close_tasks.append(vectorize_service.close())
    if hasattr(rerank_service, "close_all"):
        close_tasks.append(rerank_service.close_all())

    if close_tasks:
        await asyncio.gather(*close_tasks, return_exceptions=True)


def main() -> int:
    args = _parse_args()

    if not args.query.strip():
        _emit_json(
            {
                "success": False,
                "error": "Query must not be empty.",
                "results": [],
            }
        )
        return 2

    try:
        skill_root = _discover_skill_root()
        sys.path.insert(0, str(skill_root / "src"))

        try:
            from dotenv import load_dotenv  # type: ignore

            env_path = Path(args.env_file).expanduser().resolve() if args.env_file else skill_root / ".env"
            if env_path.exists():
                load_dotenv(env_path)
        except Exception:
            pass

        with contextlib.redirect_stdout(sys.stderr):
            from claude_memory_retrieval import (
                clear_cache,
                init_memory_retrieval_data,
                memory_retrieval,
                set_current_conv_id,
                set_current_speakers,
                set_use_reranker,
            )
            from claude_memory_retrieval.logger import setup_logging
            from claude_memory_retrieval.rerank_service import get_rerank_service
            from claude_memory_retrieval.vectorize_service import get_vectorize_service

            setup_logging()
            clear_cache()
            set_use_reranker(args.use_reranker)
            init_memory_retrieval_data(
                emb_index_path=args.emb_index_path,
                bm25_index_path=args.bm25_index_path,
                memcells_dir=args.memcells_dir,
            )
            set_current_conv_id(args.conv_id)
            set_current_speakers(
                speaker_a=args.speaker_a,
                speaker_b=args.speaker_b,
            )

            try:
                result = asyncio.run(memory_retrieval(args.query))
            finally:
                set_current_conv_id()
                set_current_speakers()
                asyncio.run(_cleanup_services(get_vectorize_service(), get_rerank_service()))

        if not isinstance(result, dict):
            result = {
                "success": False,
                "error": "memory_retrieval returned a non-dict result.",
                "results": [],
            }

        _emit_json(result)
        return 0 if result.get("success") is True else 1

    except ModuleNotFoundError as exc:
        _emit_json(
            {
                "success": False,
                "error": (
                    f"Missing Python dependency: {exc}. "
                    "Install dependencies with: python3 -m pip install -r requirements.txt"
                ),
                "results": [],
            }
        )
        return 1

    except Exception as exc:
        _emit_json(
            {
                "success": False,
                "error": str(exc),
                "results": [],
            }
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
