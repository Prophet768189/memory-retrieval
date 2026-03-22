# Interface

## Purpose

This skill bundles a standalone copy of the memory retrieval implementation behind a stable single-shot CLI.

## CLI

```bash
python3 scripts/run_memory_retrieval.py \
  --conv-id conv_0001 \
  --query "..." \
  [--speaker-a "..."] \
  [--speaker-b "..."] \
  [--use-reranker true|false] \
  [--emb-index-path /mounted/vectors] \
  [--bm25-index-path /mounted/bm25_index] \
  [--memcells-dir /mounted/memcells] \
  [--env-file /path/to/.env]
```

## Arguments

- `--conv-id`: Required. Conversation identifier, for example `conv_0015`.
- `--query`: Required. Retrieval query text.
- `--emb-index-path`: Optional. Directory containing `embedding_index_<conv_id>.pkl`. Defaults to env `MEMORY_RETRIEVAL_EMB_INDEX_PATH` or `/opt/memory/vectors`.
- `--bm25-index-path`: Optional. Directory containing `bm25_index_<conv_id>.pkl`. Defaults to env `MEMORY_RETRIEVAL_BM25_INDEX_PATH` or `/opt/memory/bm25_index`.
- `--memcells-dir`: Optional. Directory containing `memcell_list_<conv_id>.json`. Defaults to env `MEMORY_RETRIEVAL_MEMCELLS_DIR` or `/opt/memory/memcells`.
- `--speaker-a`: Optional. Used only for context formatting.
- `--speaker-b`: Optional. Used only for context formatting.
- `--use-reranker`: Optional. Defaults to env `MEMORY_RETRIEVAL_USE_RERANKER` or `true`.
- `--env-file`: Optional. Path to a dotenv file that provides embedding or reranker credentials. Defaults to env `MEMORY_RETRIEVAL_ENV_FILE`.

## Recommended Docker Layout

Mount the memory assets into a fixed in-container path:

```text
/opt/memory/
├── memcells/
├── bm25_index/
└── vectors/
```

Then Claude only needs:

```bash
python3 /opt/skills/claude-memory-retrieval/scripts/run_memory_retrieval.py \
  --conv-id conv_0001 \
  --query "..."
```

Optional environment variables:

```bash
MEMORY_RETRIEVAL_EMB_INDEX_PATH=/opt/memory/vectors
MEMORY_RETRIEVAL_BM25_INDEX_PATH=/opt/memory/bm25_index
MEMORY_RETRIEVAL_MEMCELLS_DIR=/opt/memory/memcells
MEMORY_RETRIEVAL_ENV_FILE=/opt/skills/claude-memory-retrieval/.env
MEMORY_RETRIEVAL_USE_RERANKER=true
```

## Output

Stdout always contains a single JSON object.

Success:

```json
{"success": true, "results": "..."}
```

Failure:

```json
{"success": false, "error": "...", "results": []}
```

The process exits with:

- `0` when `success` is `true`
- non-zero when `success` is `false` or a script-level error occurs

## Docker Notes

- Put this skill into the image.
- Mount the three index directories at runtime, preferably under `/opt/memory`.
- Install Python dependencies from `requirements.txt`.
- Inject embedding and reranker credentials with environment variables or `--env-file`.
- Use fixed in-container paths so the runtime command stays short and stable.

## Operational Notes

- The wrapped retrieval code may print diagnostic information during reranking. The CLI redirects that noise to stderr so stdout stays machine-readable.
- The CLI does not redesign retrieval behavior. It reuses the bundled implementation shipped inside this skill.
