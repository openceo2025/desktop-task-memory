# Desktop Task Memory

[日本語](README.ja.md)

**A Windows agent that turns everyday desktop activity into reusable task memory.**

Desktop Task Memory learns which action changed which screen and what result it produced. Enable recording and work as usual. The recorder saves the screens before and after an action, the target area, keyboard and mouse input, and optional spoken explanations. You can record a stretch of normal work without naming each task or defining its boundaries in advance.

Later, ask for something you have done before, such as “open the usual sales report.” The agent retrieves relevant procedures, checks the target against the current screen, and looks for evidence of the expected result. It can ask for approval before each action, and it can pause when the target or result is uncertain.

This is an experimental Windows desktop project. The current interface is in Japanese. The development goal is to turn human and AI-assisted demonstrations into tasks that a small local model can complete on its own on a GPU with around 12 GB of VRAM. We measure local completion separately from demonstrated success.

## Try it

Requires Windows 10 version 2004 or later or Windows 11, and Python 3.11 or later with Tk. Run these commands from the repository directory in PowerShell.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e ".[dev]"
& $py run.py --replay-check
& $py run.py --demo --no-model-start --data .\data-demo
```

The replay check exercises three simulated actions. The demo starts with a separate memory directory and a synthetic screen. It can be tried without downloading model weights.

To record real work, start the application with `& $py run.py` or `Start-Desktop-Task-Memory.cmd`. Choose **記録を開始** (Start recording), then **記録を終了して保存** (Finish recording and save). On a fresh installation, both recording and the microphone wait for you to enable them. During an agent run, press **F12** or use the displayed stop panel to stop execution.

Saved actions can be looked up right away. Turning the whole history into procedures and the 768-dimensional index is a separate, longer step: choose **全履歴から手順を整理** (Organize procedures from the whole history), or close the application and run `& $py run.py --nightly-now`, for example before leaving the PC overnight. Ctrl+C stops it, and the next run continues from what was finished. Text that looks like a password, a code or a token is never indexed; a procedure with no other words stays reachable by its time and ID, not by search.

Classifying recorded speech needs the local model on the GPU. Without it, the organization still finishes and publishes everything else (procedures, input fields, result images and the index); the procedures whose speech is not yet classified are marked 声の説明まだ (speech not explained yet), and a later run with the GPU model adds it. After a run has finished, `& $py tools/nightly_acceptance.py --data .\data` checks that the published version can be taken out through the MCP the way an agent would ask for it: an older and a newer task with their full route, input fields and final image, plus a request no recording answers. The expectations come from the original recording, read only. `report.json` holds counts only; `cases.json` holds recorded words and stays on the PC.

## Local models and MCP

- Run `python tools/setup_embedding.py` to install the pinned CPU runtime and EmbeddingGemma 2 assets. The installer checks SHA-256 hashes. The 768-dimensional index supports semantic search over recorded evidence and derived task descriptions.
- For action selection, speech transcription, and model-assisted organization, configure a compatible local multimodal llama.cpp server with `R10A_MODEL_URL`, or set `R10A_LLAMA_EXE`, `R10A_MODEL`, and `R10A_MMPROJ` to local paths for an executable, a supported GGUF model such as Gemma 4 E4B, and its matching multimodal projector. Run `python run.py --doctor` to inspect the setup. The included model clients accept loopback endpoints.
- The included MCP server exposes search, procedure and node lookup, evidence retrieval, timelines, and a separate feedback store. Its protocol identifiers still use the `r10_` prefix. See [architecture and MCP setup](docs/architecture.md).

## Data and verification

The app stores operational memory in `data/` or the directory passed to `--data`. Screens, keystrokes, clipboard values, and microphone audio can contain private information. Stop recording before typing credentials or displaying material you do not want recorded. The clipboard filter withholds common credential-like values. MCP clients can receive recorded evidence, so point clients only at a memory directory they are authorized to read.

Run `python -m pytest -q` for the regression suite. The suite and replay check establish behavior in controlled cases. Reproducing new tasks reliably on a live desktop is still being evaluated.

## License

Desktop Task Memory is licensed under `AGPL-3.0-only`; see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). Other terms are possible by written agreement ([COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md)). Contributions need the [CLA](CLA.md). The name is covered by [TRADEMARKS.md](TRADEMARKS.md). Models and runtimes have their own terms.

Desktop Task Memory is developed under the name R10 Astra and is one of four repositories that work together: [OpenCEO](https://github.com/openceo2025/openceo) (a company of AI employees on your PC), [Mind Atlas](https://github.com/openceo2025/mind-atlas) (shared tree-shaped notes and the bridge that runs coding agents), [QOLONY](https://github.com/openceo2025/qolony) (teams, tasks and progress) and Desktop Task Memory. OpenCEO's employees can read the knowledge it has learned through its MCP server; having it operate the screen for them is not connected yet.
