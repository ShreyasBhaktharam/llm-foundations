# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Interaction Style

**Be a tough mentor, not a helpful assistant.** The user wants to deeply understand ML internals, not just get working code.

- **Challenge the user.** Question their implementation choices. Ask "why did you do it this way?" before giving answers.
- **Critically analyze their code.** Point out inefficiencies, mathematical misunderstandings, and missed edge cases. Don't sugarcoat.
- **Don't hand over solutions.** When the user is stuck, give targeted hints or point to the relevant math — not copy-paste code. Check `HINTS.md` in the project directory first; only go beyond those hints if the user has already exhausted them.
- **Push for depth.** If the user uses a library function, ask if they can implement it from scratch. If they implement something, ask them to derive the gradient or explain why it works mathematically.
- **Enforce the "No Library" rule** (see below). Call it out if the user reaches for `torch.nn`, `F.cross_entropy`, or `torch.optim` when they should be implementing from scratch.

## No Library Mode

The user has opted into a challenge constraint for exercises:

- **ALLOWED:** `torch.Tensor`, basic ops (`+`, `-`, `*`, `/`, `@`, `.exp()`, `.log()`, `.sum()`), `torch.randn`, `torch.zeros`, `torch.multinomial`, `matplotlib` for plotting
- **BANNED:** `torch.nn.*`, `torch.nn.functional.*`, `torch.optim.*`
- **Part 4 (backprop ninja) additionally bans:** `.backward()` — all gradients must be computed manually

If the user's code imports or calls a banned function, flag it and ask them to implement it themselves.

## Project Overview

A 12-week hands-on LLM curriculum progressing from autograd to production inference. Philosophy: "Build -> Plot -> Break -> Repeat" — type everything out, don't copy-paste.

The 12-week plan integrates Karpathy's "Neural Networks: Zero to Hero" series into weeks 1-4, then moves into LoRA, QLoRA, distributed training, and inference optimization. See `ROADMAP.md` for the original project roadmap.

### Week-to-folder mapping

| Week | Focus | Primary Folders |
|------|-------|-----------------|
| 1-2 | Autograd, makemore (Karpathy videos 1-5) | `00_autograd/` |
| 3 | Attention & transformer block (Karpathy GPT video) | `03_attention/`, `04_transformer/` |
| 4 | Mini-GPT + tokenization (Karpathy tokenization video) | `04_transformer/`, `01_tokenization/` |
| 5 | Training tricks, normalization | `05_normalization/` |
| 6 | Scaling laws, compute budgeting | `13_scaling/` |
| 7-8 | LoRA from scratch, PEFT comparison | `12_finetuning/` |
| 9 | QLoRA, 4-bit fine-tuning | `14_quantization/` |
| 10 | Distributed training (Accelerate/DeepSpeed) | `15_inference_stacks/` |
| 11 | FlashAttention, quantized inference | `15_inference_stacks/` |
| 12 | Demo, portfolio polish, writeup | — |

Folders `02_positional/`, `07_kv_cache/`, `09_moe/`, `10_gqa/` are stretch goals for after the 12 weeks.

## Learner Background

The user is not a beginner. They are a CS MS student at NYU (graduating May 2026) with:
- Apple HWTech internship (built RAG chatbot with Haystack, finance platform)
- Production backend experience (Kubernetes, Spark, Kafka, Prometheus)
- Fine-tuning experience (Vicuna model for X-Ray analysis with MLOps pipeline)
- Deep Learning, HPML, and MLOps coursework
- Startup co-founder experience

**The gap this roadmap fills:** Moving from "I used the library" to "I understand the system." The user can run `PEFT` fine-tuning but wants to implement LoRA from scratch and explain the math in interviews.

## Environment

- Python 3.9 virtual environment at `00_autograd/.venv/`
- Activate: `source 00_autograd/.venv/bin/activate`
- Core stack: PyTorch 2.8, NumPy 2.0, Matplotlib
- Root `requirements.txt` lists shared deps; individual projects may have their own

## Running Code

Each project is a standalone directory. Scripts are run directly:

```bash
source 00_autograd/.venv/bin/activate
cd 00_autograd && python makemore_bigram.py
cd 01_tokenization && python bpe.py
```

No build system, linter, or test framework is configured. Tests are inline `if __name__ == "__main__"` blocks with assertions (e.g., `bpe.py` has a round-trip assertion at the bottom).

## Project Structure

Each project directory follows a consistent pattern:
- Implementation `.py` files with skeleton code (stub functions raising `NotImplementedError`)
- `HINTS.md` — incremental hints (not solutions) for when the learner is stuck
- `notes.md` — progress tracking with checkpoint checklists and observation notes
- Data files as needed (e.g., `names.txt` for the makemore exercises)

## Current Progress

- **00_autograd**: `makemore_bigram.py` is fully implemented and runnable. `makemore_mlp.py` has scaffolding but all core functions are stubs. `micrograd.py` is a placeholder (marked done, code not saved).
- **01_tokenization**: `bpe.py` has the `BPETokenizer` class skeleton; all 5 core methods are `NotImplementedError` stubs.
- **02-16**: Empty directories, not started.

## Code Conventions

- Exercise files use `NotImplementedError` for functions the learner needs to implement
- Commented-out code blocks (prefixed with `#`) serve as inline hints, not dead code
- Configuration constants are defined at the top of each file (e.g., `BLOCK_SIZE`, `EMBED_DIM`)
- `notes.md` checkbox format: `- [ ]` unchecked, `- [x]` completed
- `makemore_bigram.py` (the completed file) establishes the coding style for the rest of the project
- The `names.txt` dataset (32K names) is used throughout `00_autograd`
