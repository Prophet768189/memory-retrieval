---
name: claude-memory-retrieval
description: Use this skill when Claude Code needs to retrieve local conversation memories from prebuilt memcells, BM25 indexes, and embedding indexes by calling a self-contained local CLI with conv_id and query. This skill bundles its own Python implementation and preserves the existing memory_retrieval JSON output contract.
---

# Claude Memory Retrieval

Use this skill when you need local memory retrieval from prebuilt memory indexes.

Always call the bundled CLI. Do not import external repository modules and do not inspect pickle or JSON index internals yourself.

## When To Use

- You need one retrieval result for a specific `conv_id` and `query`.
- Index files already exist under mounted `memcells/`, `bm25_index/`, and `vectors/`.
- You want output compatible with the existing `memory_retrieval` contract.

## Required Inputs

- `conv_id`, such as `conv_0001`
- `query`

Optional:

- `emb_index_path`
- `bm25_index_path`
- `memcells_dir`
- `speaker_a`
- `speaker_b`
- `use_reranker`
- `env_file`

If the container follows the recommended layout, only `conv_id` and `query` are required at call time.

## How To Call

If the machine already has the Python dependencies installed:

```bash
python3 /path/to/claude-memory-retrieval/scripts/run_memory_retrieval.py \
  --conv-id conv_0001 \
  --query "What did they talk about?"
```

If dependencies are not installed yet:

```bash
python3 -m pip install -r /path/to/claude-memory-retrieval/requirements.txt
```

## Contract

- Pass `conv_id` on every call.
- Pass `speaker_a` and `speaker_b` when known.
- Prefer a fixed Docker mount layout so Claude does not need to repeat path flags on every call.
- Record the exact command, `conv_id`, `query`, stdout JSON, stderr, and exit code in your trajectory.
- Treat stdout as the tool result.
- Do not add your own parsing assumptions beyond the returned JSON contract.

## Output

The CLI preserves the existing contract:

- Success: `{"success": true, "results": "<context text>"}`
- Failure: `{"success": false, "error": "...", "results": []}`

Read [references/interface.md](references/interface.md) for the full CLI interface and Docker notes.
