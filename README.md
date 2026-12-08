# Relay

**An educational LLM inference engine built from scratch using Python and PyTorch.**

Relay is a learning-oriented implementation of an LLM inference and serving engine. It explores the systems behind autoregressive generation, model execution, batching, KV caching, request scheduling, memory management, and GPU performance.

The project takes an incremental approach: implementing inference components, understanding their underlying mechanisms, and evaluating their performance against established inference systems.

## Motivation

Modern LLM inference systems such as vLLM and SGLang involve much more than running a pretrained model. They incorporate sophisticated mechanisms for managing GPU memory, scheduling concurrent requests, optimizing attention, and maximizing hardware utilization.

Relay aims to explore these engineering concepts through a practical, from-scratch implementation, emphasizing clarity, experimentation, and performance analysis.

## Current Implementation

The initial implementation provides a basic single-request autoregressive inference engine.

It includes:

- Loading pretrained causal language models using Hugging Face Transformers.
- Tokenization and decoding through a dedicated tokenizer wrapper.
- A custom autoregressive generation loop using the model's forward pass.
- Greedy next-token selection.
- EOS-based generation termination.
- Configurable model selection and precision.

The initial generation implementation deliberately recomputes the complete input sequence at every decoding step. It serves as a simple reference implementation for understanding generation before introducing inference optimizations.

## Architecture

The project uses a modular Python package structure.

```text
src/relay/
├── __init__.py
├── __main__.py
├── engine.py
├── loader.py
└── tokenizer.py
```

| Module | Responsibility |
|---|---|
| `loader.py` | Loading pretrained models and configuring execution |
| `tokenizer.py` | Encoding, decoding, and EOS token management |
| `engine.py` | Autoregressive inference and token generation |
| `__main__.py` | Application entry point and runtime configuration |

## Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Tokenizers
- uv
- Pytest

## Getting Started

### Requirements

- Python environment compatible with the project dependencies.
- [uv](https://docs.astral.sh/uv/).
- An internet connection for downloading pretrained model weights on the first run.

### Installation

Clone the repository:

```bash
git clone https://github.com/<username>/relay.git
cd relay
```

Install dependencies:

```bash
uv sync
```

### Configuration

The application supports the following environment variables:

| Variable | Description | Default |
|---|---|---|
| `MODEL_NAME` | Hugging Face model identifier | `Qwen/Qwen3-0.6B` |
| `MODEL_DTYPE` | Model precision (`auto`, `float32`, `float16`, `bfloat16`) | `auto` |
| `HF_TOKEN` | Hugging Face authentication token, when required | Optional |

These can be configured in a local `.env` file or provided directly through the shell environment.

### Running

```bash
uv run python -m relay
```

To select a different model or precision:

```bash
MODEL_NAME=Qwen/Qwen3-0.6B MODEL_DTYPE=auto uv run python -m relay
```

## Testing

Run the test suite:

```bash
uv run pytest
```

## Project Philosophy

Relay prioritizes understanding the internals of LLM inference over building a production-ready replacement for established serving frameworks.

Implementations and optimizations are developed incrementally, with an emphasis on correctness, explicit design decisions, reproducible experiments, and measurable performance improvements.

The project is intended for educational and experimental purposes.
