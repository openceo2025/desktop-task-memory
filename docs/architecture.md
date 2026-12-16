# Architecture

## Observation, knowledge, and execution

1. **Observe.** The Windows recorder associates keyboard and mouse input with screenshots before and after actions and crops around targets. Optional microphone segments are saved with timestamps and can be transcribed later.
2. **Organize.** SQLite keeps physical actions, observations and directed transitions. Offline passes derive procedures, skill and task hypotheses, variable candidates, and links back to their evidence. EmbeddingGemma 2 indexes text and visual evidence in a shared 768-dimensional space on the CPU.
3. **Retrieve and verify.** Semantic similarity retrieves candidates. The runtime matches a candidate against the current screen. It checks approvals, performs a scoped keyboard or mouse action, and checks its expected result against the next screen. Historical coordinates are evidence about the previous run. The live target position comes from current screen matching.
4. **Record experience.** The runtime can record what was attempted and what result was observed. A human demonstration or an assisted success is tracked separately from an independently verified local result. Reliable local-only completion of more jobs is the evaluation goal.

Useful code entry points include `observation.py`, `consolidation.py`, `semantic.py`, `navigator.py`, `controller.py`, and `experience.py` in `src/r10a/`.

### How the records are used

```mermaid
flowchart LR
    A["Windows screen, input, optional voice"] --> B["Observed actions and result evidence"]
    B --> C["SQLite procedural graph"]
    B --> D["EmbeddingGemma 2: 768-dimensional index"]
    C --> D
    C --> E["Local runtime"]
    D --> E
    C --> F["MCP knowledge tools"]
    D --> F
    E --> G["Current-screen check and approved execution"]
```

MCP clients receive evidence and can make their own decisions. The desktop execution path is provided by the application.

## Local model setup

The application expects a pinned EmbeddingGemma 2 identity for semantic search. From the repository root, run `python tools/setup_embedding.py`. It downloads the runtime and model assets from fixed upstream revisions into `tools/runtime/` and verifies their SHA-256 hashes. You can use `R10A_EMBED_URL` to point the client at another loopback server with that same model contract.

For the local reasoning and audio model, either start a compatible multimodal server on loopback and set `R10A_MODEL_URL`, or provide these paths in the environment before launching the application.

```powershell
$env:R10A_LLAMA_EXE = 'C:\models\llama.cpp\llama-server.exe'
$env:R10A_MODEL = 'C:\models\gemma-4-E4B-it-Q4_K_M.gguf'
$env:R10A_MMPROJ = 'C:\models\mmproj-gemma-4-E4B-it-BF16.gguf'
python run.py --doctor
```

Without a ready model, recording and saving can still run. Transcription and model-assisted learning may wait. The GPU paths depend on the available VRAM and driver. The model files above are examples of local paths.

## MCP server

Use the repository root as the working directory. After making a local recording and organizing it, you can check the memory and query it before attaching a client.

```powershell
python tools/r10_knowledge.py --data .\data status
python tools/r10_knowledge.py --data .\data --start-embedding search "open the sales report"
python tools/r10_knowledge.py --data .\data --start-embedding serve
```

For a stdio client, set its command to the Python executable in your environment and pass these arguments. Use absolute paths when the client has a different working directory.

```text
-u <repository>/tools/r10_knowledge.py --data <memory-directory> --start-embedding serve
```

The included tool list is in [knowledge_mcp.py](../src/r10a/knowledge_mcp.py). `r10_search_memory` returns candidate procedures and facts. `r10_get_procedure` and `r10_get_node` return the steps and graph links. `r10_get_evidence` retrieves an individual image, and `r10_get_timeline` reads recorded activity in order. `r10_submit_feedback` writes to `feedback.sqlite3` and tags external results with their source.

The MCP server opens original memory read-only. It can start the CPU embedder when requested. It does not expose a desktop-input command. Evidence it returns can contain the recorded screen or text. Scope each MCP connection to an authorized memory directory.


### Review before acting

[日本語の確認手順](agent-review.ja.md)

`r10_prepare_task` gives a small, read-only first response without original input values, coordinates, paths or images. Use a non-sensitive request, e.g. `{"query":"Check Inventory","screen_anchor":"Inventory"}`. The optional anchor is a short literal subject the caller actually sees on both the current screen and the request. It must also occur in one recorded label and the first step. Without it, only a unique normalized label match qualifies. A date mismatch, multiple routes, retired steps or missing before/after references stop the handoff. A subject match does **not** prove intent or verify the live screen.

For `review_candidate`, use `procedure` as arguments to `r10_get_procedure` and `before`/`after` with `r10_get_evidence` only if allowed to read that content. Keep the revision; start again on a change. For any other state, clarify rather than replaying search results. The original search tools are still available for research. No new tool drives input, grants permission, uploads records, or proves task completion. Compare the current subject, fields and intended values, get approval before consequential actions, and verify a fresh result.

`tools/nightly_acceptance.py --data .\data` distinguishes raw candidates from a withheld control, and checks sampled historical routes, committed fields and result images. Optionally rerun with `--paraphrases .\reports\paraphrases.json`: supply a private JSON object mapping one or more selected `cases.json` `expected` IDs to different natural requests, not new answers. Only aggregate results go to `report.json`. A label-only pass says nothing about paraphrases or real UI performance. For a supervised pilot compare the same synthetic tasks with and without memory, including a moved field and a wrong subject. Measure correct results, abstentions, time, tool calls and human interventions separately.

The speech model's GPU request is not evidence of utilization. The launcher checks only its newly appended, bounded startup output for llama.cpp's reported layer count and positive CUDA device model buffer (not host memory). No current marker means unknown. The receipt records the latest classifier launch snapshot, not per-request utilization. The separately owned embedding runtime requests CPU (`-ngl 0`); an existing endpoint is unknown. `capacity.measured.build.speech_matching` is inclusive; `speech_embedding` is also included in `embedding`. Do not add these overlapping timers.
