# LLM Engineering Projects - Learning Roadmap

## Philosophy
- **Build → Plot → Break → Repeat**
- Don't copy-paste. Type it out. Debug it. Understand it.
- Each project: ~3-7 days of focused work
- Post your learnings/memes after each project

---

## Phase 1: Foundations (Weeks 1-3)

### Project 1: Tokenization & Embeddings
**Goal**: Understand how text becomes numbers

| Task | Checkpoint |
|------|------------|
| Build BPE encoder from scratch | Can tokenize arbitrary text |
| Train your own vocab on a corpus | Vocab file saved, can reload |
| Token visualizer tool | Interactive: text → token IDs → text |
| Compare one-hot vs learned embeddings | Cosine similarity plots |

**Key files to create:**
- `01_tokenization/bpe.py` - Your BPE implementation
- `01_tokenization/train_vocab.py` - Vocab training script
- `01_tokenization/visualizer.py` - Interactive visualizer
- `01_tokenization/embedding_comparison.py` - Plotting script

**Start here**: Implement `merge_pair()` function that finds and merges the most frequent byte pair.

---

### Project 2: Positional Embeddings
**Goal**: Why position matters in transformers

| Task | Checkpoint |
|------|------------|
| Implement sinusoidal PE | Matches original "Attention is All You Need" |
| Implement learned PE | Trainable embedding layer |
| Implement RoPE | Rotary embeddings working |
| Implement ALiBi | Attention bias method working |
| 3D animation of position encoding | Visual intuition |
| Ablation: remove positions | Attention collapse observed |

**Key files to create:**
- `02_positional/sinusoidal.py`
- `02_positional/learned.py`
- `02_positional/rope.py`
- `02_positional/alibi.py`
- `02_positional/visualize_3d.py`
- `02_positional/ablation.py`

**Start here**: Write the sinusoidal formula: `PE(pos, 2i) = sin(pos / 10000^(2i/d_model))`

---

### Project 3: Self-Attention & Multihead Attention
**Goal**: The core mechanism of transformers

| Task | Checkpoint |
|------|------------|
| Single-token dot-product attention | Understand QKV for one query |
| Full self-attention for sequence | Attention matrix computed |
| Multi-head attention | Multiple heads, concatenated |
| Per-head heatmaps | Visualize what each head "sees" |
| Causal masking | Future tokens blocked |

**Key files to create:**
- `03_attention/single_attention.py`
- `03_attention/self_attention.py`
- `03_attention/multihead.py`
- `03_attention/visualize_heads.py`
- `03_attention/causal_mask.py`

**Start here**: Implement `attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) @ V`

---

## Phase 2: Architecture (Weeks 4-5)

### Project 4: Transformers, QKV, & Stacking
**Goal**: Build a mini-transformer from scratch

| Task | Checkpoint |
|------|------------|
| Single transformer block | Attention + FFN + LayerNorm + residuals |
| Stack N blocks | Configurable depth |
| Train on toy data | Loss decreasing |
| QKV surgery | Swap/break components, observe effects |

**Key files to create:**
- `04_transformer/block.py`
- `04_transformer/miniformer.py`
- `04_transformer/train_toy.py`
- `04_transformer/qkv_experiments.py`

**Start here**: Implement a `TransformerBlock` class with `__init__` and `forward`.

---

### Project 5: Normalization & Activations
**Goal**: The unsung heroes of stable training

| Task | Checkpoint |
|------|------------|
| Implement LayerNorm | Matches PyTorch exactly |
| Implement RMSNorm | Simpler, often faster |
| Implement GELU, SwiGLU | Activation functions |
| Ablation study | Train with/without each |
| Layer-wise activation plots | Visualize distributions |

**Key files to create:**
- `05_normalization/layernorm.py`
- `05_normalization/rmsnorm.py`
- `05_normalization/activations.py`
- `05_normalization/ablation.py`
- `05_normalization/visualize.py`

**Start here**: LayerNorm formula: `(x - mean) / sqrt(var + eps) * gamma + beta`

---

## Phase 3: Inference & Sampling (Weeks 6-7)

### Project 6: Sampling Parameters
**Goal**: Control text generation behavior

| Task | Checkpoint |
|------|------------|
| Implement temperature scaling | Higher temp = more random |
| Implement top-k sampling | Only top k tokens considered |
| Implement top-p (nucleus) | Dynamic cutoff by probability |
| Interactive dashboard | Tune params, see outputs live |
| Entropy vs diversity plot | Quantify the tradeoff |
| temp=0 experiment | Observe repetition loops |

**Key files to create:**
- `06_sampling/temperature.py`
- `06_sampling/topk.py`
- `06_sampling/topp.py`
- `06_sampling/dashboard.py` (Streamlit/Gradio)
- `06_sampling/entropy_analysis.py`

**Start here**: Temperature scaling: `logits / temperature` before softmax.

---

### Project 7: KV Cache
**Goal**: Make inference fast

| Task | Checkpoint |
|------|------------|
| Implement naive generation | Recompute everything each step |
| Implement KV cache | Store and reuse K, V |
| Measure speedup | 2-10x faster generation |
| Cache hit/miss visualizer | See which tokens are cached |
| Memory profiling | Cache size vs sequence length |

**Key files to create:**
- `07_kv_cache/naive_generate.py`
- `07_kv_cache/cached_generate.py`
- `07_kv_cache/benchmark.py`
- `07_kv_cache/visualizer.py`
- `07_kv_cache/memory_profile.py`

**Start here**: Understand why we only need to compute K, V for new tokens.

---

## Phase 4: Advanced Architecture (Weeks 8-10)

### Project 8: Long-Context Tricks
**Goal**: Handle sequences longer than training

| Task | Checkpoint |
|------|------------|
| Sliding window attention | O(n*w) instead of O(n²) |
| Benchmark on long docs | Measure loss, speed |
| Flash attention concept | Understand memory-efficient attention |
| Perplexity vs context length | Find the collapse point |

**Key files to create:**
- `08_long_context/sliding_window.py`
- `08_long_context/benchmark.py`
- `08_long_context/perplexity_plot.py`

---

### Project 9: Mixture of Experts (MoE)
**Goal**: Sparse computation for scale

| Task | Checkpoint |
|------|------------|
| 2-expert router | Tokens routed dynamically |
| Expert utilization histogram | Is routing balanced? |
| FLOP comparison | Sparse vs dense |
| Load balancing loss | Prevent expert collapse |

**Key files to create:**
- `09_moe/router.py`
- `09_moe/expert_layer.py`
- `09_moe/analysis.py`

---

### Project 10: Grouped Query Attention (GQA)
**Goal**: Memory-efficient attention variant

| Task | Checkpoint |
|------|------------|
| Convert MHA to GQA | Fewer K, V heads |
| Speed benchmark | Faster than vanilla MHA |
| Ablate group count | Find sweet spot |

**Key files to create:**
- `10_gqa/grouped_attention.py`
- `10_gqa/benchmark.py`

---

## Phase 5: Training (Weeks 11-13)

### Project 11: Pretraining Objectives
**Goal**: How LLMs learn language

| Task | Checkpoint |
|------|------------|
| Causal LM (GPT-style) | Predict next token |
| Masked LM (BERT-style) | Predict masked tokens |
| Prefix LM | Mixed objective |
| Loss curve comparison | Which learns faster? |
| Generate samples | Note qualitative differences |

**Key files to create:**
- `11_pretraining/causal_lm.py`
- `11_pretraining/masked_lm.py`
- `11_pretraining/prefix_lm.py`
- `11_pretraining/compare.py`

---

### Project 12: Finetuning → Instruction Tuning → RLHF
**Goal**: Make models useful

| Task | Checkpoint |
|------|------------|
| Finetune on custom dataset | Domain adaptation |
| Instruction tuning | "Summarize: ..." format |
| Build reward model | Score outputs |
| PPO for 10 steps | Reward improving |

**Key files to create:**
- `12_finetuning/finetune.py`
- `12_finetuning/instruction_tune.py`
- `12_finetuning/reward_model.py`
- `12_finetuning/ppo.py`

---

### Project 13: Scaling Laws
**Goal**: Understand compute-optimal training

| Task | Checkpoint |
|------|------------|
| Train tiny/small/medium models | Same data, different sizes |
| Plot loss vs model size | Chinchilla-style |
| Benchmark wall-clock, VRAM | Practical costs |
| Extrapolate scaling curve | Predict larger models |

**Key files to create:**
- `13_scaling/train_sizes.py`
- `13_scaling/scaling_plot.py`
- `13_scaling/benchmark.py`

---

## Phase 6: Production (Weeks 14-16)

### Project 14: Quantization
**Goal**: Make models smaller and faster

| Task | Checkpoint |
|------|------------|
| Post-Training Quantization (PTQ) | INT8 weights |
| Quantization-Aware Training (QAT) | Train with fake quant |
| Export to GGUF/AWQ | Portable formats |
| Accuracy drop analysis | Perplexity comparison |

**Key files to create:**
- `14_quantization/ptq.py`
- `14_quantization/qat.py`
- `14_quantization/export.py`
- `14_quantization/evaluate.py`

---

### Project 15: Inference Stacks
**Goal**: Production-ready serving

| Task | Checkpoint |
|------|------------|
| HuggingFace baseline | Measure throughput |
| Port to vLLM | Faster inference |
| DeepSpeed inference | Optimize further |
| Comparison table | Throughput, latency, VRAM |

**Key files to create:**
- `15_inference_stacks/hf_baseline.py`
- `15_inference_stacks/vllm_serve.py`
- `15_inference_stacks/deepspeed_serve.py`
- `15_inference_stacks/benchmark.py`

---

### Project 16: Synthetic Data
**Goal**: Create training data programmatically

| Task | Checkpoint |
|------|------------|
| Generate toy dataset | LLM-generated examples |
| Add noise, dedupe | Clean the data |
| Create eval splits | Train/val/test |
| Compare learning curves | Real vs synthetic |

**Key files to create:**
- `16_synthetic_data/generate.py`
- `16_synthetic_data/clean.py`
- `16_synthetic_data/split.py`
- `16_synthetic_data/compare.py`

---

## 🎯 How to Use This Roadmap

1. **Start Project 1 today** - Don't overthink, just begin
2. **Create the file structure** - Run the setup script
3. **Write code, don't copy** - Type every line yourself
4. **When stuck**: 
   - Re-read the math
   - Print intermediate tensors
   - Compare with reference implementations AFTER attempting
5. **Checkpoint each task** - Don't move on until it works
6. **Document learnings** - `notes.md` in each folder

---

## 📚 Minimal Prerequisites

- Python basics
- NumPy fundamentals
- Basic PyTorch (tensors, autograd)
- Linear algebra (matrix multiplication, dot products)

**If shaky on any**: Spend 2-3 days on fundamentals first.

---

## 🛠️ Recommended Setup

```bash
# Create environment
python -m venv llm-env
source llm-env/bin/activate

# Core dependencies
pip install torch numpy matplotlib
pip install jupyter tqdm

# Later projects will need more - install as you go
```

---

## Let's Begin! 🚀

**Your first task**: Create the folder structure and start Project 1.

Ask me when you:
- Get stuck on implementation
- Want to verify your approach
- Need hints (not solutions!)
- Want to discuss your results

Remember: The goal is understanding, not completion speed.

