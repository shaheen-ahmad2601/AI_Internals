# LLM Internals: From Prompt to Output

> A complete guide to how Large Language Models work, from the basics to advanced topics.
> It follows a single prompt as it travels through the model and becomes an answer, then covers how models are trained, aligned, served, extended and evaluated.

---

## Table of Contents

**Part I: Foundations**
1. [What Is a Large Language Model?](#1-what-is-a-large-language-model)
2. [A Short History: From N-grams to Transformers](#2-a-short-history-from-n-grams-to-transformers)
3. [The Math You Need (and Nothing More)](#3-the-math-you-need-and-nothing-more)
4. [The Big Picture: Prompt → Output in One Diagram](#4-the-big-picture-prompt--output-in-one-diagram)

**Part II: The Forward Pass, Step by Step**

5. [Step 0: The Prompt and Chat Templates](#5-step-0-the-prompt-and-chat-templates)
6. [Step 1: Tokenization](#6-step-1-tokenization)
7. [Step 2: Embeddings](#7-step-2-embeddings)
8. [Step 3: Positional Information](#8-step-3-positional-information)
9. [Step 4: The Transformer Block](#9-step-4-the-transformer-block)
10. [Step 5: Self-Attention in Depth](#10-step-5-self-attention-in-depth)
11. [Step 6: The Feed-Forward Network (MLP)](#11-step-6-the-feed-forward-network-mlp)
12. [Step 7: Normalization and the Residual Stream](#12-step-7-normalization-and-the-residual-stream)
13. [Step 8: From Hidden State to Logits](#13-step-8-from-hidden-state-to-logits)
14. [Step 9: Decoding and Sampling](#14-step-9-decoding-and-sampling)
15. [Step 10: The Generation Loop and Detokenization](#15-step-10-the-generation-loop-and-detokenization)

**Part III: Inference Engineering**

16. [Prefill vs Decode](#16-prefill-vs-decode)
17. [The KV Cache](#17-the-kv-cache)
18. [Making Attention Fast: FlashAttention and PagedAttention](#18-making-attention-fast-flashattention-and-pagedattention)
19. [Batching, Speculative Decoding and Serving](#19-batching-speculative-decoding-and-serving)
20. [Quantization](#20-quantization)
21. [Parallelism for Inference](#21-parallelism-for-inference)

**Part IV: How Models Learn**

22. [Pretraining](#22-pretraining)
23. [Loss, Backpropagation and Optimizers](#23-loss-backpropagation-and-optimizers)
24. [Scaling Laws](#24-scaling-laws)
25. [Distributed Training](#25-distributed-training)
26. [Post-Training: SFT, RLHF, DPO and Beyond](#26-post-training-sft-rlhf-dpo-and-beyond)
27. [Reasoning Models and Test-Time Compute](#27-reasoning-models-and-test-time-compute)
28. [Parameter-Efficient Fine-Tuning (LoRA, QLoRA) and Distillation](#28-parameter-efficient-fine-tuning-lora-qlora-and-distillation)

**Part V: Architecture Variants**

29. [Encoder, Decoder, Encoder-Decoder](#29-encoder-decoder-encoder-decoder)
30. [Mixture of Experts (MoE)](#30-mixture-of-experts-moe)
31. [Long Context](#31-long-context)
32. [Beyond Transformers: State Space Models and Hybrids](#32-beyond-transformers-state-space-models-and-hybrids)
33. [Multimodal Models](#33-multimodal-models)

**Part VI: Using LLMs**

34. [Prompting and In-Context Learning](#34-prompting-and-in-context-learning)
35. [Embedding Models and Retrieval-Augmented Generation (RAG)](#35-embedding-models-and-retrieval-augmented-generation-rag)
36. [Tool Use, Function Calling and Agents](#36-tool-use-function-calling-and-agents)
37. [Structured Output and Constrained Decoding](#37-structured-output-and-constrained-decoding)

**Part VII: Understanding and Trusting LLMs**

38. [Interpretability: Looking Inside](#38-interpretability-looking-inside)
39. [Failure Modes: Hallucination, Bias and Security](#39-failure-modes-hallucination-bias-and-security)
40. [Evaluation and Benchmarks](#40-evaluation-and-benchmarks)

**Part VIII: Putting It All Together**

41. [Full Worked Example With Tensor Shapes](#41-full-worked-example-with-tensor-shapes)
42. [A Tiny GPT in ~100 Lines of PyTorch](#42-a-tiny-gpt-in-100-lines-of-pytorch)
43. [Formula Cheat Sheet](#43-formula-cheat-sheet)
44. [Glossary](#44-glossary)
45. [Further Reading](#45-further-reading)

---

# Part I: Foundations

## 1. What Is a Large Language Model?

![LLM Internals: From Prompt to Output](images/llm-internals-overview.png)

A **language model** is a function that assigns probabilities to sequences of text. In practice, a modern LLM answers one question over and over:

> *Given all the text so far, what is the probability of each possible next token?*

Formally, for a sequence of tokens $x_1, x_2, \dots, x_T$, the model factorizes the probability of the whole sequence with the chain rule:

$$
P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})
$$

This is called **autoregressive** modeling: each token is predicted from the tokens before it.

**"Large"** refers to:
- **Parameters**: the learned numbers inside the model (billions to trillions of them).
- **Data**: trillions of training tokens.
- **Compute**: the training runs use thousands of GPUs for weeks or months.

### What an LLM is and isn't

| An LLM **is** | An LLM **is not** |
|---|---|
| A huge, fixed mathematical function (after training) | A database that looks up facts |
| A next-token probability predictor | A program that "knows" it is right |
| Stateless between calls (memory is the context you send) | Learning from your conversation (unless fine-tuned later) |
| Deterministic given the same inputs and greedy decoding | Deterministic when sampling with temperature > 0 |

The surprising discovery of the last decade is that **next-token prediction at scale** produces abilities like translation, summarization, coding, arithmetic and multi-step reasoning, because predicting text well requires modeling the processes that produced it.

---

## 2. A Short History: From N-grams to Transformers

| Era | Approach | Key idea | Limitation |
|---|---|---|---|
| 1950s–2000s | **N-gram models** | Count how often word sequences occur: $P(w_t \mid w_{t-2}, w_{t-1})$ | Can't see beyond n−1 words; no notion of similar words |
| 2003 | **Neural LM** (Bengio et al.) | Learn word vectors + a neural net to predict the next word | Fixed small window |
| 2013 | **Word2Vec / GloVe** | Words as dense vectors; "king − man + woman ≈ queen" | One vector per word, no context |
| 2014–2017 | **RNNs / LSTMs / GRUs** | Process text one step at a time with a hidden state | Sequential (slow to train), forgets long-range info |
| 2014–2015 | **Attention** (Bahdanau; Luong) | Let the decoder "look back" at all encoder states | Still attached to RNNs |
| 2017 | **Transformer** ("Attention Is All You Need") | Drop recurrence; use only attention + MLPs; fully parallel | Cost grows quadratically with sequence length |
| 2018 | **GPT-1, BERT** | Pretrain on unlabeled text, then fine-tune | Small (100M–340M params) |
| 2019–2020 | **GPT-2, GPT-3, T5** | Scale up; in-context (few-shot) learning emerges | Not instruction-following |
| 2020 | **Scaling laws** | Loss falls predictably as a power law with size, data, compute | |
| 2022 | **InstructGPT / ChatGPT, Chinchilla** | RLHF makes models helpful chat assistants; compute-optimal training | |
| 2023–2024 | **Open-weight models, long context, multimodal, MoE** | Llama, Mistral, Mixtral, Claude, Gemini; 100K–1M+ token contexts | |
| 2024–present | **Reasoning models & agents** | RL on verifiable tasks, long chain-of-thought, tool use | |

---

## 3. The Math You Need (and Nothing More)

### 3.1 Vectors and matrices
- A **vector** is a list of numbers: `[0.2, -1.3, 0.7]`. In LLMs, every token becomes a vector of size $d_{model}$ (for example 4096).
- A **matrix** is a grid of numbers. Multiplying a vector by a matrix **transforms** it into a new vector (possibly of a different size).
- Almost all computation in an LLM is **matrix multiplication** (matmul). This is why GPUs, which do matmuls extremely fast, are central.

### 3.2 Dot product = similarity
$$
\mathbf{a} \cdot \mathbf{b} = \sum_i a_i b_i
$$
A large dot product means the vectors point in similar directions. Attention is built on this.

### 3.3 Softmax: turning scores into probabilities
$$
\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$
- Every output is positive and they sum to 1.
- Larger inputs get exponentially larger shares.

Example: `z = [2.0, 1.0, 0.1]` → `softmax ≈ [0.659, 0.242, 0.099]`.

### 3.4 A neuron and a layer
A linear layer computes $y = Wx + b$. A non-linearity (activation) like ReLU, GELU or SiLU is applied after it, so stacked layers can represent complex functions rather than just one big linear map.

### 3.5 Loss and gradient descent
- The **loss** measures how wrong the model is. For LLMs it is **cross-entropy**: $-\log P(\text{correct next token})$.
- The **gradient** says how to change each parameter to reduce the loss.
- **Gradient descent** nudges each parameter: $\theta \leftarrow \theta - \eta \nabla_\theta L$, where $\eta$ is the learning rate.
- **Backpropagation** is the algorithm that computes all gradients efficiently with the chain rule.

### 3.6 Shapes notation used in this guide

| Symbol | Meaning | Typical value |
|---|---|---|
| $B$ | Batch size | 1–512 |
| $T$ | Sequence length (tokens) | 1–1,000,000 |
| $V$ | Vocabulary size | 32K–256K |
| $d$ or $d_{model}$ | Hidden size | 768–16,384 |
| $L$ | Number of layers | 12–128 |
| $H$ | Number of attention heads | 12–128 |
| $d_h$ | Head dimension = $d/H$ | 64–128 |
| $d_{ff}$ | MLP hidden size | ~2.7×–4× $d$ |

---

## 4. The Big Picture: Prompt → Output in One Diagram

```
 "What is the capital of France?"
              │
              ▼
 ┌─────────────────────────────┐
 │ 0. Chat template            │  wrap with roles / special tokens
 └─────────────────────────────┘
              │
              ▼
 ┌─────────────────────────────┐
 │ 1. Tokenizer                │  text → token IDs  [1724, 374, 279, ...]
 └─────────────────────────────┘
              │
              ▼
 ┌─────────────────────────────┐
 │ 2. Embedding lookup         │  IDs → vectors   (T × d)
 └─────────────────────────────┘
              │
              ▼
 ┌─────────────────────────────┐
 │ 3. Positional info (RoPE…)  │  the model learns word order
 └─────────────────────────────┘
              │
              ▼
 ┌─────────────────────────────┐   ×L layers
 │ 4. Transformer block        │◄──────────┐
 │   ├ Norm → Self-Attention   │           │
 │   ├ + residual              │           │
 │   ├ Norm → MLP / MoE        │           │
 │   └ + residual              │───────────┘
 └─────────────────────────────┘
              │
              ▼
 ┌─────────────────────────────┐
 │ 5. Final norm + LM head     │  last vector → logits  (V scores)
 └─────────────────────────────┘
              │
              ▼
 ┌─────────────────────────────┐
 │ 6. Softmax + sampling       │  temperature, top-p … → pick token "Paris"
 └─────────────────────────────┘
              │
              ▼
 ┌─────────────────────────────┐
 │ 7. Append & repeat          │  until <end> token or max length
 └─────────────────────────────┘
              │
              ▼
 ┌─────────────────────────────┐
 │ 8. Detokenize               │  IDs → "The capital of France is Paris."
 └─────────────────────────────┘
```

Key insight: **one forward pass produces exactly one new token.** A 500-token answer means 500 forward passes (made cheap by the KV cache, Section 17).

---

# Part II: The Forward Pass, Step by Step

## 5. Step 0: The Prompt and Chat Templates

A chat model never sees "messages" as structured objects. Everything is flattened into **one long token sequence** using a **chat template** with special tokens marking roles.

A generic (ChatML-style) example:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

The model then continues the text after `assistant`. When it emits the end-of-turn token (`<|im_end|>` here), generation stops.

Important consequences:
- **System prompts** are just text at the start of the sequence; their "authority" comes from training, not from a separate mechanism.
- **Multi-turn memory** = the client resends the whole conversation each time.
- **Tool calls, images and documents** are also serialized into this sequence with their own special tokens or formats.
- Each model family has its own template; using the wrong one degrades quality noticeably.

---

## 6. Step 1: Tokenization

Neural networks work with numbers, not text. The **tokenizer** splits text into **tokens** (pieces of words) and maps each to an integer ID from a fixed **vocabulary**.

```
"Tokenization is fun!"
 → ["Token", "ization", " is", " fun", "!"]
 → [ 3404,    2065,      374,   2523,   0 ]
```

### 6.1 Why not characters or whole words?

| Unit | Vocab size | Sequence length | Problem |
|---|---|---|---|
| Characters | ~100s | Very long | Expensive; model must learn spelling from scratch |
| Words | Millions | Short | Can't handle new words, typos, other languages ("out-of-vocabulary") |
| **Subwords** | 32K–256K | Medium | Best tradeoff: common words are 1 token, rare words split into pieces |

Rule of thumb for English: **1 token ≈ 4 characters ≈ 0.75 words**.

### 6.2 Byte Pair Encoding (BPE): worked example

BPE (used by GPT, Llama, Claude-style tokenizers and many others) learns merges from a corpus:

1. Start with every character (or byte) as a token.
2. Count every adjacent pair.
3. Merge the most frequent pair into a new token.
4. Repeat until the vocabulary reaches the target size.

Corpus with word counts: `hug ×10, pug ×5, pun ×12, bun ×4, hugs ×5`

```
Initial split:  h u g | p u g | p u n | b u n | h u g s
Base vocab:     {b, g, h, n, p, s, u}

Pair counts:    u+g = 10+5+5 = 20   ← most frequent
                u+n = 12+4   = 16
                h+u = 10+5   = 15 ...
Merge 1: u g → "ug"      →  h ug | p ug | p u n | b u n | h ug s

Pair counts:    u+n = 16  ← most frequent
                h+ug = 15
Merge 2: u n → "un"      →  h ug | p ug | p un | b un | h ug s

Merge 3: h ug → "hug"    →  hug | p ug | p un | b un | hug s
```

To tokenize new text, apply the learned merges in the same order. A word never seen before (`"bug"`) still works: `b` + `ug`.

### 6.3 Tokenizer variants

| Algorithm | Used by | Idea |
|---|---|---|
| **BPE** | GPT-2/3/4, Llama 3, many others | Greedy frequent-pair merges |
| **Byte-level BPE** | GPT-2 onward | Operates on UTF-8 bytes, so *any* string is encodable (no unknown token) |
| **WordPiece** | BERT | Merges chosen by likelihood gain, not raw frequency |
| **Unigram LM** | T5, many SentencePiece models | Start with a large vocab and prune tokens that least hurt likelihood |
| **SentencePiece** | Llama 1/2, T5, Gemma | A library that treats input as a raw stream (spaces become `▁`), can run BPE or Unigram |

### 6.4 Special tokens
- `<bos>` / `<s>`: beginning of sequence
- `<eos>` / `</s>`: end of sequence (stops generation)
- `<pad>`: padding for batching
- Role / turn markers: `<|im_start|>`, `<|start_header_id|>`, etc.
- Tool, image and thinking delimiters in modern models

### 6.5 Why tokenization explains weird behavior
- **Spelling and counting letters** ("how many r's in strawberry") is hard because the model sees `["str", "aw", "berry"]`, not letters.
- **Arithmetic** suffers when numbers split inconsistently (`"12345"` → `["123", "45"]`). Some tokenizers split digits individually to help.
- **Non-English text** often needs more tokens per word, making it more expensive and using more context.
- **Leading spaces matter**: `" Paris"` and `"Paris"` are different tokens.
- **Glitch tokens**: tokens that existed in the tokenizer's training data but rarely appeared in the model's training data can produce strange outputs.

### 6.6 Vocabulary size tradeoff
- **Bigger vocab** → shorter sequences (cheaper attention, more text per context) but bigger embedding and output matrices, and rare tokens get less training.
- Modern trend: larger vocabularies (Llama 2: 32K → Llama 3: 128K) for better multilingual and code efficiency.

---

## 7. Step 2: Embeddings

Each token ID is used as a row index into the **embedding matrix** $W_E$ of shape $V \times d$.

```
Token IDs:  [1724, 374, 279]                       shape (T,)
                │
W_E (V × d):  row 1724 → [ 0.12, -0.53, ..., 0.08]
              row  374 → [-0.91,  0.22, ..., 0.33]
              row  279 → [ 0.05,  0.17, ..., -0.6]
                │
X:                                                 shape (T, d)
```

This is just a lookup (mathematically, multiplying a one-hot vector by $W_E$).

### What do embeddings capture?
After training, the embedding space is organized by meaning and usage:
- Similar tokens sit close together (`" cat"` near `" dog"`).
- Directions can encode relationships (the famous `king − man + woman ≈ queen` from word2vec).
- But the **input embedding is context-free**: `" bank"` has one vector whether it's a river bank or a money bank. **The transformer layers add context**, so by the middle layers the vector for `" bank"` reflects its meaning in this sentence.

### Size
For Llama 3 8B: $V = 128{,}256$, $d = 4096$ → about **525M parameters** just for the embedding table.

**Weight tying**: some models reuse $W_E$ (transposed) as the output layer (Section 13) to save parameters. GPT-2 does; many larger models don't.

---

## 8. Step 3: Positional Information

Attention by itself is **permutation-invariant**: "dog bites man" and "man bites dog" would look identical. The model needs position information.

### 8.1 Sinusoidal (original Transformer)
Add a fixed vector to each embedding:
$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$
Different dimensions oscillate at different frequencies, like the hands of a clock.

### 8.2 Learned absolute positions (GPT-2, BERT)
A trainable table of $T_{max} \times d$ vectors. Simple, but cannot go past $T_{max}$.

### 8.3 RoPE: Rotary Position Embedding (Llama, Mistral, Qwen, most modern models)
Instead of adding a vector, RoPE **rotates** the query and key vectors by an angle proportional to the position. Pairs of dimensions $(x_{2i}, x_{2i+1})$ are rotated by angle $pos \cdot \theta_i$, where $\theta_i = \text{base}^{-2i/d_h}$:

$$
\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} =
\begin{pmatrix} \cos(pos\,\theta_i) & -\sin(pos\,\theta_i) \\ \sin(pos\,\theta_i) & \cos(pos\,\theta_i) \end{pmatrix}
\begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}
$$

Why it's elegant: the dot product of a rotated query at position $m$ and a rotated key at position $n$ depends only on **$m - n$** (relative distance). So the model gets relative position for free, applied inside attention.

### 8.4 ALiBi
Adds a penalty to attention scores proportional to distance: $score_{ij} - m \cdot |i-j|$. No embeddings at all, and it extrapolates to longer sequences reasonably well.

### 8.5 Extending context length
A model trained on 8K tokens usually fails at 32K, because it has never seen those rotation angles. Fixes for RoPE models:
- **Position Interpolation (PI)**: squeeze new positions into the trained range (divide positions by a factor).
- **NTK-aware scaling**: increase the RoPE base so high-frequency dimensions are preserved.
- **YaRN**: frequency-dependent interpolation plus an attention temperature fix.
- **Larger base from the start**: Llama 3 uses base 500,000 instead of 10,000.
- Usually followed by a short fine-tune on long documents.

---

## 9. Step 4: The Transformer Block

A decoder-only LLM is a stack of $L$ identical blocks (each with its own weights). A modern **pre-norm** block:

```
          x  (T × d)
          │
          ├──────────────┐
          ▼              │
      RMSNorm            │
          ▼              │
   Multi-Head Attention  │   ← tokens exchange information
          ▼              │
          + ◄────────────┘   residual connection
          │
          ├──────────────┐
          ▼              │
      RMSNorm            │
          ▼              │
     MLP (SwiGLU) / MoE  │   ← each token processed independently
          ▼              │
          + ◄────────────┘   residual connection
          │
          ▼
          x'  (T × d)
```

In code:
```python
def block(x):
    x = x + attention(rms_norm(x))   # communicate between tokens
    x = x + mlp(rms_norm(x))         # compute / recall per token
    return x
```

A helpful mental model:
- **Attention = communication.** Tokens gather information from earlier tokens.
- **MLP = computation and memory.** Each token's vector is transformed; much factual knowledge appears to be stored here.
- **Residual stream = shared bus.** Every layer reads from and writes into the same running vector.

### Typical configurations

| Model | Layers $L$ | $d_{model}$ | Heads $H$ | KV heads | $d_{ff}$ | Vocab | Context |
|---|---|---|---|---|---|---|---|
| GPT-2 small (124M) | 12 | 768 | 12 | 12 | 3072 | 50,257 | 1,024 |
| GPT-3 (175B) | 96 | 12,288 | 96 | 96 | 49,152 | 50,257 | 2,048 |
| Llama 2 7B | 32 | 4096 | 32 | 32 | 11,008 | 32,000 | 4,096 |
| Llama 3 8B | 32 | 4096 | 32 | 8 | 14,336 | 128,256 | 8,192 (3.1: 128K) |
| Llama 3 70B | 80 | 8192 | 64 | 8 | 28,672 | 128,256 | 8,192 (3.1: 128K) |

### Parameter count rule of thumb
Per layer: attention ≈ $4d^2$ (Q, K, V, O projections) + MLP ≈ $8d^2$ (with $d_{ff}=4d$) → **≈ $12d^2$ per layer**.

$$
N \approx 12 \cdot L \cdot d^2 \quad (\text{plus } V \cdot d \text{ for embeddings})
$$

Check with GPT-3: $12 \times 96 \times 12288^2 \approx 1.74 \times 10^{11}$ ≈ **175B**. ✓

---

## 10. Step 5: Self-Attention in Depth

Attention is how a token **looks at other tokens** and pulls in relevant information. In *"The animal didn't cross the street because **it** was too tired"*, attention lets `it` gather information from `animal`.

### 10.1 Queries, Keys and Values
Each token's vector $x$ is projected three ways with learned matrices:

$$
Q = XW_Q, \quad K = XW_K, \quad V = XW_V
$$

| Vector | Intuition | Analogy (library) |
|---|---|---|
| **Query** $q$ | "What am I looking for?" | Your search request |
| **Key** $k$ | "What do I contain / advertise?" | The label on each book |
| **Value** $v$ | "What I'll hand over if selected" | The book's content |

### 10.2 Scaled dot-product attention

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
$$

1. **Scores**: $QK^\top$ gives a $T \times T$ matrix: how well each query matches each key.
2. **Scale** by $\sqrt{d_k}$: without it, dot products grow with dimension, softmax saturates and gradients vanish.
3. **Mask** $M$: the **causal mask** sets future positions to $-\infty$ so a token can't see the tokens after it.
4. **Softmax** each row → attention weights summing to 1.
5. **Weighted sum** of values → the output for each token.

### 10.3 Worked numeric example
Three tokens `["I", "love", "cats"]`, $d_k = 2$. Compute the output for the query at `"cats"`.

```
q_cats = [1, 0]

k_I    = [1, 0]    v_I    = [1, 0]
k_love = [0, 1]    v_love = [0, 2]
k_cats = [1, 1]    v_cats = [1, 1]

Scores  q·k:          [1,     0,     1    ]
Scaled  ÷ √2:         [0.707, 0,     0.707]
exp:                  [2.028, 1.000, 2.028]   sum = 5.056
Softmax weights:      [0.401, 0.198, 0.401]

Output = 0.401·[1,0] + 0.198·[0,2] + 0.401·[1,1]
       = [0.802, 0.797]
```
`"cats"` pulled mostly from `"I"` and itself, a little from `"love"`.

### 10.4 The causal mask
```
            keys →   The   cat   sat   on
queries  The        [ ✓     ✗     ✗     ✗ ]
   ↓     cat        [ ✓     ✓     ✗     ✗ ]
         sat        [ ✓     ✓     ✓     ✗ ]
         on         [ ✓     ✓     ✓     ✓ ]
```
✗ = $-\infty$ before softmax → weight 0. This is what makes the model **autoregressive** and lets training compute the loss at every position in parallel.

### 10.5 Multi-head attention
Rather than one attention with $d$ dimensions, split into $H$ heads of size $d_h = d/H$, each with its own $W_Q, W_K, W_V$. Heads run in parallel, outputs are concatenated and mixed by $W_O$:

$$
\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_H)\,W_O
$$

Different heads learn different jobs: one tracks the previous token, one matches brackets, one links pronouns to nouns, one copies repeated patterns (induction heads, Section 38).

### 10.6 Saving memory: MQA, GQA, MLA

| Variant | K/V heads | KV-cache size | Quality |
|---|---|---|---|
| **MHA** (multi-head) | $H$ | 1× (baseline) | Best |
| **GQA** (grouped-query) | $G$ groups, $1 < G < H$ | $G/H$ | Near MHA |
| **MQA** (multi-query) | 1 | $1/H$ | Some loss |
| **MLA** (multi-head latent, DeepSeek-V2/V3) | Compressed latent vector, expanded on the fly | Much smaller | Near or above MHA |

Llama 3 8B uses GQA with 32 query heads and 8 KV heads: a **4× smaller KV cache**.

### 10.7 Attention cost
Computing $QK^\top$ costs $O(T^2 \cdot d)$. Doubling the context quadruples the attention compute. This is the central challenge of long-context models (Sections 18, 31).

### 10.8 Minimal implementation
```python
import torch, torch.nn.functional as F, math

def causal_self_attention(x, Wq, Wk, Wv, Wo, n_heads):
    B, T, d = x.shape
    dh = d // n_heads
    # project and split into heads: (B, H, T, dh)
    q = (x @ Wq).view(B, T, n_heads, dh).transpose(1, 2)
    k = (x @ Wk).view(B, T, n_heads, dh).transpose(1, 2)
    v = (x @ Wv).view(B, T, n_heads, dh).transpose(1, 2)

    scores = q @ k.transpose(-2, -1) / math.sqrt(dh)        # (B, H, T, T)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    scores = scores.masked_fill(mask, float('-inf'))
    weights = F.softmax(scores, dim=-1)
    out = weights @ v                                        # (B, H, T, dh)

    out = out.transpose(1, 2).contiguous().view(B, T, d)     # merge heads
    return out @ Wo
```

---

## 11. Step 6: The Feed-Forward Network (MLP)

After attention, every token passes **independently** through the same small two-layer network.

### Classic MLP (GPT-2)
$$
\text{MLP}(x) = W_2\,\text{GELU}(W_1 x)
$$
Expand to $d_{ff} = 4d$, apply a non-linearity, project back to $d$.

### SwiGLU (Llama, Mistral, most modern models)
$$
\text{SwiGLU}(x) = W_{down}\big(\text{SiLU}(W_{gate}x) \odot W_{up}x\big)
$$
A **gated** unit: one branch decides how much of the other passes through. It has three matrices, so $d_{ff}$ is usually about $\frac{8}{3}d$ to keep the parameter count similar (Llama 3 8B: $d_{ff} = 14{,}336 = 3.5 \times 4096$).

### Activation functions

| Name | Formula | Notes |
|---|---|---|
| ReLU | $\max(0, x)$ | Original Transformer |
| GELU | $x \cdot \Phi(x)$ | Smooth; GPT-2, BERT |
| SiLU / Swish | $x \cdot \sigma(x)$ | Used inside SwiGLU |

### What the MLP does
- About **two-thirds of the parameters** live in the MLPs.
- Research suggests MLPs act like **key-value memories**: the first layer detects patterns ("the context is about the Eiffel Tower"), the second writes associated information ("Paris", "France") into the residual stream.
- Knowledge-editing methods (e.g., ROME) locate and modify specific facts in mid-layer MLPs.

---

## 12. Step 7: Normalization and the Residual Stream

### 12.1 Residual connections
Each sub-layer **adds** its output to its input: $x \leftarrow x + f(x)$.
- Gradients flow straight through the addition, which makes very deep networks trainable.
- It creates the **residual stream**: a running vector per token that every layer reads and writes. Information written early can be read many layers later.

### 12.2 Layer normalization
Keeps activations at a stable scale.

**LayerNorm**:
$$
\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

**RMSNorm** (Llama, most modern LLMs): skip the mean subtraction, cheaper and works as well:
$$
\text{RMSNorm}(x) = \gamma \odot \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}}
$$

### 12.3 Pre-norm vs post-norm
- **Post-norm** (original 2017 Transformer): `x = norm(x + f(x))`. Hard to train deep models; needs careful warmup.
- **Pre-norm** (GPT-2 onward): `x = x + f(norm(x))`. Much more stable; the standard today. A final norm is applied after the last block.

Other stabilizers seen in modern models: **QK-norm** (normalize queries and keys before the dot product), logit soft-capping, and careful initialization.

---

## 13. Step 8: From Hidden State to Logits

After the last block and final norm, each position has a vector $h \in \mathbb{R}^d$. To predict the next token, we use **only the last position's vector** (at inference).

The **LM head** (unembedding) $W_U$ of shape $d \times V$ projects it to one score per vocabulary token:

$$
\text{logits} = h\,W_U \in \mathbb{R}^V
$$

```
h_last (4096)  ×  W_U (4096 × 128,256)  =  logits (128,256)

    token       logit
    " Paris"    18.2
    " Lyon"     11.7
    " the"       9.4
    " a"         8.1
    ...           ...
```

**Logits** are raw, unbounded scores. Softmax turns them into a probability distribution:
$$
P(\text{token}_i) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}
$$

During **training**, logits are computed at **every** position at once, and each is compared to the actual next token (Section 22).

---

## 14. Step 9: Decoding and Sampling

The model gives a probability distribution; a **decoding strategy** picks the actual token.

### 14.1 Greedy decoding
Always pick the highest-probability token. Deterministic, good for short factual answers, but prone to repetition and bland text in long outputs.

### 14.2 Temperature
Divide logits by $T$ before softmax:
$$
P_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
$$

With logits `[2.0, 1.0, 0.1]`:

| Temperature | Probabilities | Effect |
|---|---|---|
| $T \to 0$ | `[1.00, 0.00, 0.00]` | Equivalent to greedy |
| $T = 0.5$ | `[0.864, 0.117, 0.019]` | Sharper, more focused |
| $T = 1.0$ | `[0.659, 0.242, 0.099]` | The model's actual distribution |
| $T = 2.0$ | `[0.502, 0.304, 0.194]` | Flatter, more random / creative |

### 14.3 Truncation strategies
- **Top-k**: keep only the $k$ most likely tokens, renormalize, sample.
- **Top-p (nucleus)**: keep the smallest set of tokens whose cumulative probability ≥ $p$ (for example 0.9). Adapts automatically: few candidates when the model is confident, many when it isn't.
- **Min-p**: keep tokens whose probability ≥ $p_{min} \times p_{max}$. Scales the cutoff with the model's confidence.

### 14.4 Penalties and biases
- **Repetition penalty**: reduce logits of tokens already generated.
- **Frequency / presence penalty**: subtract a value proportional to (or merely based on whether) a token already appeared.
- **Logit bias**: manually boost or ban specific tokens.

### 14.5 Beam search
Keep the $b$ best partial sequences at each step, ranked by total log-probability. Good for translation and speech recognition; for open-ended chat it tends to produce generic, repetitive text, so chat models use sampling.

### 14.6 Typical order of operations
```python
import numpy as np

def sample_next_token(logits, temperature=0.8, top_k=50, top_p=0.95, rng=np.random):
    if temperature == 0:
        return int(np.argmax(logits))                 # greedy
    logits = logits / temperature                     # 1. temperature
    if top_k:                                         # 2. top-k
        kth = np.sort(logits)[-top_k]
        logits = np.where(logits < kth, -np.inf, logits)
    probs = np.exp(logits - logits.max())             # 3. softmax (stable)
    probs /= probs.sum()
    if top_p < 1.0:                                   # 4. top-p
        order = np.argsort(-probs)
        cum = np.cumsum(probs[order])
        cutoff = order[cum > top_p][1:]               # keep the token that crosses p
        probs[cutoff] = 0
        probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))       # 5. sample
```

### 14.7 Why outputs vary
- Sampling with $T > 0$ is random by design.
- Even at $T = 0$, outputs can vary slightly across runs because GPU floating-point arithmetic is not perfectly associative and batch composition changes the order of operations.

---

## 15. Step 10: The Generation Loop and Detokenization

```python
tokens = tokenizer.encode(chat_template(messages))
for _ in range(max_new_tokens):
    logits = model(tokens)[-1]           # forward pass, last position only
    next_id = sample_next_token(logits)
    if next_id in stop_token_ids:
        break
    tokens.append(next_id)
    stream_to_user(tokenizer.decode_incremental(next_id))
```

### Stopping conditions
1. The model emits an **end-of-sequence / end-of-turn** token.
2. A **max tokens** limit is reached.
3. A user-defined **stop sequence** appears in the text.
4. The total sequence fills the **context window**.

### Detokenization
Token IDs map back to byte strings that are concatenated. With byte-level BPE, a single emoji or Chinese character may span several tokens, so streaming decoders buffer bytes until they form valid UTF-8.

### Streaming
Because tokens are produced one at a time, servers stream them (e.g., via Server-Sent Events). This is why you see the answer "typing out".

---

# Part III: Inference Engineering

## 16. Prefill vs Decode

Serving an LLM request has two very different phases:

| | **Prefill** | **Decode** |
|---|---|---|
| What | Process the whole prompt at once | Generate output tokens one by one |
| Parallelism | All $T$ prompt tokens in parallel | 1 new token per step per sequence |
| Bottleneck | **Compute-bound** (big matmuls) | **Memory-bandwidth-bound** (read all weights for one token) |
| Latency metric | **TTFT**: Time To First Token | **TPOT / ITL**: Time Per Output Token |
| Produces | The KV cache + the first token | One token + one new KV entry per step |

Why decode is memory-bound: to produce a single token, the GPU must read **every weight** from memory. A 70B model in 16-bit is 140 GB; at ~3 TB/s bandwidth that's ~47 ms per step regardless of how little math is done. **Batching** many users together amortizes that read.

Compute per token: a forward pass costs roughly **$2N$ FLOPs per token** ($N$ = parameters), since each weight does one multiply and one add.

---

## 17. The KV Cache

### 17.1 The problem
At step $t$, the new token needs attention over all previous keys and values. Without caching, we'd recompute K and V for the entire sequence at every step: $O(T^2)$ wasted work.

### 17.2 The fix
Keys and values for past tokens **never change** (because of the causal mask). So store them:

```
Step 1 (prefill): compute K,V for "The cat sat"     → cache = [K1..K3], [V1..V3]
Step 2:  new token "on"  → compute only q4,k4,v4    → append k4,v4 to cache
         attention: q4 · [k1,k2,k3,k4]
Step 3:  new token "the" → compute q5,k5,v5         → append ...
```
Each decode step now processes **one** token through the network.

### 17.3 How big is it?
$$
\text{KV bytes per token} = 2 \times L \times n_{kv\_heads} \times d_h \times \text{bytes per value}
$$
(the 2 is for K and V)

| Model | Calculation (fp16 = 2 bytes) | Per token | 8K tokens | 128K tokens |
|---|---|---|---|---|
| Llama 2 7B (MHA, 32 KV heads) | 2 × 32 × 32 × 128 × 2 | 512 KiB | 4 GiB | 64 GiB |
| Llama 3 8B (GQA, 8 KV heads) | 2 × 32 × 8 × 128 × 2 | 128 KiB | 1 GiB | 16 GiB |

The KV cache, not the weights, often limits how many users and how much context a GPU can serve. This drives GQA/MQA/MLA, KV-cache quantization, sliding-window attention and cache eviction research.

### 17.4 Prompt caching
If many requests share the same prefix (a long system prompt, a document, few-shot examples), the server can **reuse the KV cache** for that prefix. This cuts TTFT and cost dramatically. Providers expose this as "prompt caching"; it only works for an identical **prefix**, so put stable content first and variable content last.

---

## 18. Making Attention Fast: FlashAttention and PagedAttention

### 18.1 FlashAttention
Naive attention writes the full $T \times T$ score matrix to slow GPU memory (HBM), then reads it back for softmax, then again for the multiply with V. FlashAttention:
- **Tiles** Q, K, V into blocks that fit in fast on-chip SRAM.
- Uses an **online softmax** (running max and running sum) so softmax can be computed block by block.
- Never materializes the full $T \times T$ matrix.

Result: exact same output, **memory linear in $T$** instead of quadratic, and 2–4× faster. FlashAttention-2 and -3 improved GPU utilization further.

### 18.2 PagedAttention (vLLM)
KV caches grow unpredictably. Allocating one contiguous block per request wastes lots of memory (fragmentation, over-reservation). PagedAttention stores the KV cache in **fixed-size pages** (like OS virtual memory), with a block table mapping each sequence to its pages. Benefits: near-zero waste, and shared prefixes can point to the same pages (copy-on-write).

---

## 19. Batching, Speculative Decoding and Serving

### 19.1 Continuous (in-flight) batching
Static batching waits for the whole batch to finish; short answers sit idle waiting for long ones. **Continuous batching** inserts new requests and removes finished ones **at every decode step**, keeping the GPU full. This gave several-fold throughput gains and is standard in vLLM, TGI, TensorRT-LLM and SGLang.

### 19.2 Chunked prefill and disaggregation
- **Chunked prefill**: split long prompts into chunks interleaved with decode steps, so one huge prompt doesn't stall everyone else.
- **Prefill/decode disaggregation**: run the two phases on different GPU pools, since one is compute-bound and the other bandwidth-bound.

### 19.3 Speculative decoding
Decode is memory-bound, so the big model has spare compute. Use it:
1. A small, fast **draft model** proposes $k$ tokens.
2. The big **target model** checks all $k$ in **one** forward pass.
3. Accept each draft token with probability $\min\left(1, \frac{p_{target}(x)}{q_{draft}(x)}\right)$; at the first rejection, resample from the normalized $\max(0, p - q)$ and discard the rest.

This rejection-sampling rule guarantees the output distribution is **exactly** the target model's. Typical speedups: 2–3×.

Variants: **Medusa** (extra prediction heads on the model itself), **EAGLE** (drafting from the model's hidden states), **lookahead decoding**, **prompt-lookup decoding** (draft by copying n-grams from the prompt, great for editing tasks), and **multi-token prediction** heads trained into the model.

### 19.4 Key serving metrics

| Metric | Meaning |
|---|---|
| **TTFT** | Time to first token (dominated by prefill and queueing) |
| **TPOT / ITL** | Time per output token / inter-token latency |
| **Throughput** | Total tokens/second across all users |
| **Goodput** | Throughput that meets latency targets |

There is a fundamental tradeoff: bigger batches → higher throughput but slower per-user speed.

---

## 20. Quantization

Storing weights with fewer bits reduces memory and speeds up memory-bound decode.

### 20.1 Number formats

| Format | Bits | Bytes/param | 7B model size | Notes |
|---|---|---|---|---|
| FP32 | 32 | 4 | 28 GB | Training master weights |
| FP16 / BF16 | 16 | 2 | 14 GB | Standard for inference; BF16 has FP32's range |
| FP8 (E4M3/E5M2) | 8 | 1 | 7 GB | Native on H100+, used for training and inference |
| INT8 | 8 | 1 | 7 GB | Near-lossless with good methods |
| INT4 / FP4 | 4 | 0.5 | 3.5 GB | Small quality loss with good methods |
| 2–3 bit | 2–3 | ~0.3 | ~2.5 GB | Noticeable degradation |

### 20.2 How it works
Map floats to integers with a **scale** (and optionally a zero point):
$$
q = \text{round}\left(\frac{w}{s}\right), \qquad \hat{w} = s \cdot q
$$
Scales are stored per tensor, per channel or per **group** (e.g., every 128 weights). Smaller groups = better accuracy, slightly more overhead.

### 20.3 The outlier problem
LLM activations contain a few **outlier features** with huge magnitudes. Naive INT8 quantization of activations ruins them. Solutions:
- **LLM.int8()**: keep outlier dimensions in FP16.
- **SmoothQuant**: mathematically shift difficulty from activations into weights.

### 20.4 Popular methods

| Method | Type | Idea |
|---|---|---|
| **GPTQ** | Weight-only, post-training | Quantize column by column, correcting remaining weights to compensate error (second-order info) |
| **AWQ** | Weight-only, post-training | Protect the ~1% of weights that matter most (found via activation magnitude) by scaling |
| **GGUF (llama.cpp)** | File format + k-quant schemes | CPU/Apple Silicon friendly, mixed precision per tensor (Q4_K_M, Q5_K_M, etc.) |
| **bitsandbytes NF4** | Weight-only | 4-bit "NormalFloat" grid matched to normally distributed weights; used in QLoRA |
| **QAT** | Quantization-aware training | Simulate quantization during training so the model adapts |
| **KV-cache quantization** | Cache | Store K/V in 8 or 4 bits to fit longer contexts |

---

## 21. Parallelism for Inference

When a model doesn't fit on one GPU (or to go faster):

| Strategy | How | Communication |
|---|---|---|
| **Tensor parallelism (TP)** | Split each weight matrix across GPUs (e.g., attention heads per GPU) | Heavy, every layer → needs fast interconnect (NVLink) |
| **Pipeline parallelism (PP)** | Different layers on different GPUs | Activations passed between stages |
| **Expert parallelism (EP)** | Different MoE experts on different GPUs | All-to-all token routing |
| **Data parallelism / replicas** | Full copies serve different requests | None during inference |
| **Sequence / context parallelism** | Split a very long sequence across GPUs (e.g., ring attention) | K/V blocks passed around a ring |

Rule of thumb for memory: weights (params × bytes) + KV cache (Section 17) + activations/overhead (~10–20%).

---

# Part IV: How Models Learn

## 22. Pretraining

Pretraining is where the model acquires language, knowledge and most of its abilities.

### 22.1 The objective: next-token prediction
Given a sequence, predict each token from the ones before it. Because of the causal mask, **one forward pass trains $T$ predictions at once**:

```
Input :  <bos>  The   cat   sat   on    the
Target:  The    cat   sat   on    the   mat
```

$$
\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})
$$

This is **self-supervised**: the labels come from the text itself, so any text is training data.

### 22.2 Perplexity
$$
\text{PPL} = e^{\mathcal{L}}
$$
Intuition: the model is "as confused as if choosing uniformly among PPL tokens". Lower is better. A perplexity of 10 means the model is, on average, as uncertain as picking among 10 equally likely options.

### 22.3 Data
- **Sources**: web crawls (Common Crawl), books, Wikipedia, scientific papers, code (GitHub), math, forums, multilingual text, and increasingly **synthetic data** generated by other models.
- **Scale**: modern models train on roughly 10–40 trillion tokens.
- **Pipeline**:
  1. Text extraction from HTML/PDF
  2. Language identification
  3. **Quality filtering** (heuristics, classifiers trained to find "educational" or high-quality text)
  4. **Deduplication** (exact and near-duplicate via MinHash), which reduces memorization and wasted compute
  5. Removal of toxic content and personal information
  6. **Data mixing**: choosing proportions of web/code/math/books
  7. **Decontamination**: removing benchmark test sets
- **Curriculum / annealing**: many runs end with a phase on the highest-quality data and a decaying learning rate, which noticeably boosts benchmark scores.

### 22.4 Packing
Documents are concatenated with `<eos>` separators and cut into fixed-length chunks (e.g., 8,192 tokens) so no compute is wasted on padding.

### 22.5 What pretraining produces
A **base model**: an excellent text continuer that has absorbed grammar, facts, reasoning patterns and coding skills, but doesn't follow instructions reliably. Ask a base model "What is the capital of France?" and it might continue with "What is the capital of Germany?" because that's what lists of quiz questions look like.

---

## 23. Loss, Backpropagation and Optimizers

### 23.1 Cross-entropy, concretely
If the correct next token got probability 0.659, the loss at that position is $-\ln(0.659) = 0.417$. If it got 0.01, the loss is 4.6. The model is punished heavily for being confidently wrong.

### 23.2 Backpropagation
1. **Forward pass**: compute predictions and loss, storing intermediate activations.
2. **Backward pass**: apply the chain rule from the loss back through every layer to get $\partial \mathcal{L} / \partial \theta$ for every parameter.
3. **Update**: the optimizer adjusts parameters.

Training costs about **3× a forward pass** (forward + backward ≈ 2× forward), giving the famous estimate:
$$
C_{train} \approx 6 N D \text{ FLOPs}
$$
($N$ = parameters, $D$ = training tokens). Example: a 70B model on 15T tokens ≈ $6 \times 7 \times 10^{10} \times 1.5 \times 10^{13} \approx 6.3 \times 10^{24}$ FLOPs.

### 23.3 AdamW: the standard optimizer
Keeps for every parameter a running mean of gradients $m$ (momentum) and of squared gradients $v$:
$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
$$
$$
\theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\,\theta_{t-1}\right)
$$
- Momentum smooths noisy gradients.
- Dividing by $\sqrt{v}$ gives each parameter its own adaptive step size.
- $\lambda$ is **decoupled weight decay** (the "W"), a regularizer.

Newer optimizers such as **Muon**, Shampoo and SOAP (which precondition whole matrices) have shown efficiency gains in some large runs.

### 23.4 Learning-rate schedule
```
LR
 │     ____________
 │    /            \___
 │   /                 \____
 │  /                       \_____
 │ /                              \___
 └──────────────────────────────────────► steps
   warmup        cosine (or WSD) decay
```
- **Warmup**: start tiny to avoid early instability.
- **Cosine decay** or **WSD** (warmup–stable–decay), which holds the LR flat and decays only at the end, convenient for continued training.

### 23.5 Stability tricks
- **Gradient clipping** (cap the gradient norm, e.g., 1.0)
- **Mixed precision**: compute in BF16/FP8, keep FP32 master weights
- **Loss spike handling**: skip bad batches or roll back to a checkpoint
- **z-loss** on logits, QK-norm, careful initialization

### 23.6 Memory for training
With AdamW and mixed precision, roughly **16 bytes per parameter** before activations:

| Item | Bytes/param |
|---|---|
| BF16 weights | 2 |
| BF16 gradients | 2 |
| FP32 master weights | 4 |
| Adam $m$ (FP32) | 4 |
| Adam $v$ (FP32) | 4 |
| **Total** | **16** |

A 7B model needs ~112 GB just for this, more than a single 80 GB GPU. Hence distributed training (Section 25) and **activation checkpointing** (recompute activations during the backward pass instead of storing them).

---

## 24. Scaling Laws

Loss decreases as a smooth **power law** in model size $N$, data $D$ and compute $C$:
$$
L(N, D) \approx E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$
$E$ is the irreducible loss (the entropy of text itself).

### Kaplan et al. (2020)
Showed the power laws; suggested scaling model size faster than data.

### Chinchilla (Hoffmann et al., 2022)
Re-did the analysis and found **parameters and tokens should scale equally**. Compute-optimal ratio: **~20 tokens per parameter**. Chinchilla (70B, 1.4T tokens) beat Gopher (280B, 300B tokens) with the same compute.

### Beyond Chinchilla: over-training for inference
Chinchilla optimizes *training* compute. But a model is trained once and served billions of times, so it pays to train a **smaller model on far more data**. Llama 3 8B saw ~15T tokens: about **1,900 tokens per parameter**, roughly 100× the Chinchilla ratio.

### Emergence
Some abilities appear to "switch on" at certain scales. Later work argued much of this is an artifact of all-or-nothing metrics (exact-match); with smoother metrics, improvement is often gradual. Both views agree that capability grows predictably with scale overall.

### Other scaling axes
- **Test-time compute**: letting the model think longer improves results (Section 27).
- **Data quality**: better data shifts the whole curve down.
- **Data constraints**: high-quality human text is finite; repeating data a few epochs is fine, beyond that returns diminish, which motivates synthetic data.

---

## 25. Distributed Training

Training frontier models takes thousands of GPUs. Several kinds of parallelism are combined ("**3D/4D/5D parallelism**"):

| Strategy | Splits | Notes |
|---|---|---|
| **Data parallelism (DP)** | The batch | Each GPU has a full copy; gradients are averaged with all-reduce |
| **ZeRO / FSDP** | Optimizer states (stage 1), + gradients (2), + weights (3) across DP ranks | Memory per GPU drops roughly linearly with GPU count |
| **Tensor parallelism (TP)** | Individual matmuls | Within a node (fast NVLink) |
| **Pipeline parallelism (PP)** | Layers into stages | Micro-batches fill the pipeline; scheduling reduces idle "bubbles" |
| **Sequence / context parallelism** | The sequence dimension | Needed for long-context training |
| **Expert parallelism (EP)** | MoE experts | All-to-all communication |

Other key ingredients:
- **Gradient accumulation**: simulate large batches with several smaller steps.
- **Checkpointing** to survive hardware failures (frequent at this scale).
- **MFU** (Model FLOPs Utilization): fraction of theoretical peak actually achieved; 35–55% is typical for well-tuned large runs.

---

## 26. Post-Training: SFT, RLHF, DPO and Beyond

Post-training turns a base model into a helpful, honest, harmless **assistant**.

```
Base model ──► SFT ──► Preference tuning (RLHF / DPO) ──► RL on verifiable tasks ──► Assistant
```

### 26.1 Supervised Fine-Tuning (SFT) / Instruction tuning
Train on high-quality (prompt, ideal response) pairs written by humans or strong models, formatted with the chat template. Loss is usually computed **only on the assistant's tokens**. Teaches format, tone, instruction following, refusing harmful requests. Tens of thousands to millions of examples.

### 26.2 RLHF: Reinforcement Learning from Human Feedback
1. **Collect comparisons**: humans see two responses and pick the better one.
2. **Train a reward model (RM)**: an LLM with a scalar output, trained so the preferred response scores higher (Bradley–Terry loss):
$$
\mathcal{L}_{RM} = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big)
$$
3. **Optimize the policy with RL (usually PPO)** to maximize reward, with a **KL penalty** keeping it close to the SFT model:
$$
\max_\pi \; \mathbb{E}\big[r(x, y)\big] - \beta\,\text{KL}\big(\pi(y|x)\,\|\,\pi_{SFT}(y|x)\big)
$$

The KL penalty prevents **reward hacking**: exploiting flaws in the reward model (e.g., getting verbose or sycophantic because raters liked that).

### 26.3 DPO: Direct Preference Optimization
Skips the reward model and RL loop. A mathematical rearrangement shows the optimal RLHF policy can be trained directly on preference pairs:
$$
\mathcal{L}_{DPO} = -\log \sigma\left(\beta \log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right)
$$
Simpler and more stable. Variants: IPO, KTO (needs only thumbs-up/down), ORPO, SimPO.

### 26.4 RLAIF and Constitutional AI
Use an AI model, guided by a written set of principles (a "constitution"), to critique and rank responses instead of (or in addition to) humans. Scales feedback cheaply and makes the target values explicit. Anthropic introduced Constitutional AI for training Claude.

### 26.5 RL with verifiable rewards (RLVR)
For math, code and other checkable tasks, the reward is computed automatically: did the answer match? Do the unit tests pass? No reward model to hack (though graders can still be gamed).
- **GRPO** (Group Relative Policy Optimization, DeepSeek): sample a group of answers per prompt, use each answer's reward relative to the group mean as its advantage: $A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$. No separate value (critic) network needed.

### 26.6 Other post-training ingredients
- **Safety training**: red-teaming data, refusal behavior, avoiding over-refusal.
- **Tool-use and agent training**: trajectories involving function calls and environments.
- **Long-context fine-tuning**.
- **Model merging**: averaging weights of fine-tuned variants.
- **Character / persona training**: consistent personality and values.

---

## 27. Reasoning Models and Test-Time Compute

### 27.1 Chain-of-thought (CoT)
Asking a model to "think step by step" improves math and logic, because:
- Each generated token is another forward pass, giving the model **more computation** per problem.
- Intermediate results are written into the context, acting as **working memory**.

### 27.2 Reasoning models
Models such as OpenAI's o-series, DeepSeek-R1, Claude with extended thinking and Gemini thinking models are trained with large-scale RL (Section 26.5) to produce long internal reasoning before answering. During RL, behaviors emerge such as:
- Breaking problems into steps
- Self-verification ("let me check this")
- Backtracking ("wait, that's wrong")
- Trying alternative approaches

### 27.3 Test-time compute scaling
Accuracy improves with more thinking tokens, a new scaling axis alongside parameters and data. Ways to spend inference compute:
- **Longer chains of thought** (sequential)
- **Self-consistency / majority voting**: sample many answers, take the most common (parallel)
- **Best-of-N** with a verifier or reward model
- **Tree search** over reasoning steps, guided by **process reward models** (PRMs) that score each step

### 27.4 Faithfulness caveat
The written reasoning is not guaranteed to be the *actual* computation the model used. Research shows models sometimes reach answers via cues they don't mention. CoT is useful evidence about the model's reasoning, not a perfect window into it.

---

## 28. Parameter-Efficient Fine-Tuning (LoRA, QLoRA) and Distillation

Fully fine-tuning a 70B model needs over a terabyte of GPU memory. **PEFT** methods train a tiny number of new parameters.

### 28.1 LoRA (Low-Rank Adaptation)
Freeze the original weight $W$ ($d \times k$). Learn a low-rank update:
$$
W' = W + \frac{\alpha}{r} BA, \quad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll d
$$
- $B$ is initialized to zero, so training starts from the original model.
- With $d = k = 4096$ and $r = 16$: $2 \times 4096 \times 16 = 131K$ params instead of 16.8M, about **0.8%**.
- After training, merge $BA$ into $W$: **zero extra inference cost**. Or keep many small adapters and swap them per user/task.

### 28.2 QLoRA
Load the frozen base model in **4-bit NF4**, train LoRA adapters in BF16 on top. Fine-tuning a 65–70B model on a single 48 GB GPU becomes possible.

### 28.3 Other PEFT methods
- **Adapters**: small bottleneck MLPs inserted between layers.
- **Prefix / prompt tuning**: learn "virtual token" embeddings prepended to the input.
- **DoRA**: splits weights into magnitude and direction, applies LoRA to direction.
- **IA³**: learn scaling vectors for activations.

### 28.4 When to fine-tune vs prompt vs RAG

| Need | Best tool |
|---|---|
| New facts that change often | **RAG** |
| Specific format, style, tone | Prompting first, then **fine-tuning** |
| New skill / domain language | **Fine-tuning** |
| Lower cost / latency at scale | **Distillation** into a smaller model |

### 28.5 Knowledge distillation
Train a small **student** to imitate a large **teacher**:
- **Hard-label / sequence-level**: fine-tune on the teacher's generated outputs.
- **Soft-label**: match the teacher's full probability distribution (KL divergence on logits), which carries much richer information ("Paris 0.9, Lyon 0.05" says more than just "Paris").
Many small open models are distilled from larger ones.

---

# Part V: Architecture Variants

## 29. Encoder, Decoder, Encoder-Decoder

| Type | Attention | Training objective | Examples | Best for |
|---|---|---|---|---|
| **Encoder-only** | Bidirectional (sees whole input) | Masked LM: predict hidden tokens | BERT, RoBERTa, DeBERTa | Classification, embeddings, search |
| **Decoder-only** | Causal (sees only past) | Next-token prediction | GPT, Llama, Claude, Mistral, Gemini | General generation, chat — the dominant design |
| **Encoder-decoder** | Encoder bidirectional; decoder causal + **cross-attention** to encoder | Span corruption / seq2seq | T5, BART, original Transformer, Whisper | Translation, summarization, speech |

**Why decoder-only won**: one simple architecture, every token is a training signal, scales cleanly, and any task can be phrased as "continue this text".

**Cross-attention**: queries come from the decoder, keys and values from the encoder output. It's how the decoder "reads" the source sentence.

---

## 30. Mixture of Experts (MoE)

Replace each dense MLP with many **expert** MLPs plus a **router** that sends each token to only a few of them.

```
             token vector
                  │
              ┌───▼───┐
              │Router │  → scores for each expert, pick top-k (e.g., 2 of 8)
              └───┬───┘
       ┌──────┬───┴──┬──────┬─────┐
       ▼      ▼      ▼      ▼     ▼
     [E1]   [E2]   [E3]   ...   [E8]       only selected experts run
       └──────┴──┬───┴──────┴─────┘
                 ▼
        weighted sum of chosen experts' outputs
```

- **Total vs active parameters**: Mixtral 8x7B has ~47B total parameters but uses only ~13B per token. DeepSeek-V3 has 671B total, ~37B active.
- You get the **knowledge capacity** of a huge model at the **compute cost** of a small one.
- But **all** experts must sit in memory, so memory needs follow the total size.

### Challenges
- **Load balancing**: routers tend to collapse onto a few favorite experts. Fixes: auxiliary balancing loss, router biases adjusted during training (auxiliary-loss-free balancing), capacity limits.
- **Communication**: experts live on different GPUs; tokens are shuffled with all-to-all operations.
- **Fine-grained and shared experts**: many small experts plus one or more always-on "shared" experts (DeepSeek-MoE) improve specialization.

Experts don't specialize in human topics like "biology"; they tend to specialize in token types and syntactic patterns.

---

## 31. Long Context

Context windows have grown from 2K (GPT-3) to 128K–1M+ tokens. What makes this hard and how it's solved:

| Challenge | Solutions |
|---|---|
| $O(T^2)$ attention compute | FlashAttention, sparse attention, sliding windows, linear attention |
| KV-cache memory grows with $T$ | GQA/MQA/MLA, KV quantization, cache eviction (keep "heavy hitter" tokens, attention sinks) |
| Positions beyond training length | RoPE scaling (PI, NTK, YaRN), larger RoPE base, long-context fine-tuning |
| Training data with long dependencies | Long documents, books, code repos, synthetic long tasks |
| Using the info well | Better training; "lost in the middle" effect (models attend best to beginning and end) |

### Attention patterns
- **Sliding window attention**: each token attends only to the last $w$ tokens (Mistral 7B); information still propagates further through stacked layers.
- **Interleaved local/global layers**: most layers use windows, a few use full attention (Gemma 2/3 style).
- **Attention sinks**: models dump excess attention onto the first token(s); keeping them in the cache stabilizes streaming generation.

### Evaluating long context
- **Needle in a haystack**: hide a fact in a long document and ask for it. Most modern models pass this easily.
- Harder tests (RULER, multi-hop reasoning over long documents) show effective context is often shorter than the advertised maximum.

### Long context vs RAG
Long context is simpler and lets the model see everything; RAG is cheaper and scales to unlimited corpora. They're increasingly combined.

---

## 32. Beyond Transformers: State Space Models and Hybrids

Transformers' cost grows with sequence length. Alternatives aim for **linear-time** processing with a **constant-size state**, like RNNs, while still training in parallel.

| Architecture | Idea |
|---|---|
| **Linear attention** | Replace softmax with a kernel so attention becomes a running sum: $O(T)$ |
| **RWKV** | RNN-style model trainable in parallel like a Transformer |
| **S4 / State Space Models** | Continuous-time linear systems discretized for sequences |
| **Mamba** | SSM with **selective** (input-dependent) parameters, deciding what to remember or forget per token, plus a hardware-aware parallel scan |
| **Hybrids** (Jamba, Zamba, some Nemotron and Qwen variants) | Mostly Mamba/linear layers with a few attention layers for precise recall |

Tradeoff: fixed-size states compress the past, so pure SSMs struggle with **exact recall** (copying, looking up a phone number from earlier). A small number of attention layers largely fixes this, which is why hybrids are popular.

**Diffusion language models** are another research direction: generate all tokens in parallel and refine them over several denoising steps instead of left-to-right.

---

## 33. Multimodal Models

### 33.1 Vision
The common recipe ("LLaVA-style"):
1. A **vision encoder** (often a ViT trained with CLIP/SigLIP-style contrastive learning) splits the image into patches (e.g., 14×14 pixels) and encodes each into a vector.
2. A **projector** (an MLP or cross-attention resampler) maps image vectors into the LLM's embedding space.
3. These **image tokens** are inserted into the sequence alongside text tokens.
4. The LLM attends over text and image tokens together.

A single image can cost hundreds to thousands of tokens depending on resolution. High-resolution images are often tiled.

**Natively multimodal** models train on interleaved image/text data from early in pretraining rather than bolting on vision later.

### 33.2 Audio
- Speech recognition: encoder-decoder models like Whisper (spectrogram → text).
- Audio-native LLMs convert audio to **discrete audio tokens** with a neural codec, so the model can both understand and generate speech directly.

### 33.3 Image generation
Either the LLM produces discrete image tokens (autoregressive), or it conditions a separate **diffusion model**. Some systems unify both.

### 33.4 CLIP: aligning text and images
Train an image encoder and a text encoder so matching (image, caption) pairs have high dot product and mismatched pairs low (contrastive loss). This shared space powers zero-shot classification, image search and the vision encoders in many multimodal LLMs.

---

# Part VI: Using LLMs

## 34. Prompting and In-Context Learning

### 34.1 In-context learning (ICL)
LLMs can learn a task from examples in the prompt, **without any weight updates**:
```
English: cheese → French: fromage
English: house  → French: maison
English: dog    → French:
```
The model outputs `chien`. This "few-shot learning" emerged with GPT-3.

**How?** Mechanistically, **induction heads** (Section 38) implement a "find the previous occurrence of this pattern and copy what came next" algorithm. Theoretical work also shows attention can implement something like gradient descent on in-context examples.

### 34.2 Prompting techniques

| Technique | What | When |
|---|---|---|
| **Clear instructions** | State the task, audience, format, constraints | Always |
| **Role / system prompt** | "You are an expert tax accountant..." | Set tone and expertise |
| **Few-shot examples** | Show input → output pairs | Specific formats, edge cases |
| **Chain-of-thought** | "Think step by step" / allow reasoning before the answer | Math, logic, multi-step |
| **Structured delimiters** | XML tags, Markdown sections around documents | Long or multi-part inputs |
| **Prefilling** | Start the assistant's response yourself (e.g., `{`) | Force a format |
| **Decomposition / prompt chaining** | Split into several calls, each doing one step | Complex workflows |
| **Self-critique** | Ask the model to review and improve its answer | Quality-sensitive tasks |

### 34.3 Why prompting works (internals view)
- Everything in the context shapes the attention patterns and residual stream for later tokens.
- The prompt **conditions** the distribution: "You are an expert" shifts probability towards expert-like continuations seen in training.
- Position matters: instructions at the end of a long context are often followed more reliably; long documents work well placed before the question.

---

## 35. Embedding Models and Retrieval-Augmented Generation (RAG)

### 35.1 Embedding models
A separate model (often encoder-style) maps a whole text to **one vector**. Similar meanings → nearby vectors. Similarity is measured with **cosine similarity**:
$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|}
$$
Trained contrastively on (query, relevant passage) pairs.

### 35.2 RAG pipeline
```
 Indexing (offline)
 Documents → Chunk (e.g., 300–1000 tokens, with overlap) → Embed → Vector DB

 Query time
 Question → Embed → Similarity search (top-k) → [Rerank] → Insert chunks into prompt → LLM → Answer + citations
```

### 35.3 Making RAG work well
- **Chunking**: respect document structure (headings, paragraphs); add context like the document title to each chunk ("contextual retrieval").
- **Hybrid search**: combine dense vectors with keyword search (BM25); keywords catch exact names, IDs and codes.
- **Reranking**: a cross-encoder scores (query, chunk) pairs jointly, more accurately than vector similarity.
- **Query rewriting**: expand or rephrase the question; generate a hypothetical answer and search with it (HyDE).
- **Approximate nearest neighbor (ANN) indexes**: HNSW, IVF, product quantization let you search billions of vectors fast.
- **Evaluation**: measure retrieval (recall@k) separately from generation (faithfulness to retrieved text).

### 35.4 Why RAG
- Fresh and private knowledge without retraining
- Citations and verifiability
- Fewer hallucinations on factual questions

---

## 36. Tool Use, Function Calling and Agents

### 36.1 Function calling
The model is given tool descriptions (name, purpose, JSON Schema for parameters). When useful, it emits a structured call instead of plain text:

```json
{"tool": "get_weather", "input": {"city": "Paris", "unit": "celsius"}}
```
The **application** executes the tool and sends the result back as a new message. The model then continues. The model never executes anything itself; it only produces text that the host program interprets.

### 36.2 Agents
An agent is an LLM in a **loop** with tools:
```
while not done:
    action = llm(goal, history, tool_results)   # think + choose a tool
    result = execute(action)                     # run code, search, edit files...
    history.append(action, result)
```
Patterns:
- **ReAct**: interleave reasoning ("Thought") and actions ("Action", "Observation").
- **Plan-and-execute**: write a plan first, then carry it out.
- **Multi-agent**: an orchestrator delegates sub-tasks to sub-agents with their own contexts.
- **Memory**: summaries, notes files or vector stores to persist beyond one context window.
- **Context management**: compaction/summarization when the history gets long.

### 36.3 Model Context Protocol (MCP)
An open standard for connecting LLM applications to tools and data sources. A tool provider writes one MCP server; any MCP-compatible client (IDEs, chat apps, agent frameworks) can use it.

### 36.4 Challenges
- Errors compound over many steps.
- **Prompt injection**: tool results (web pages, emails) may contain instructions an attacker planted (Section 39).
- Cost and latency of long loops.
- Knowing when to stop or ask a human.

---

## 37. Structured Output and Constrained Decoding

Asking nicely for JSON usually works, but not always. **Constrained decoding** guarantees it:
1. Convert a JSON Schema or grammar into a state machine.
2. At each step, compute which tokens are **valid** given the text so far.
3. Set the logits of invalid tokens to $-\infty$ before sampling.

```
Generated so far: {"name": "Ada", "age":
Valid next tokens: digits, whitespace           ← letters masked out
```

Libraries and features: Outlines, XGrammar, llama.cpp grammars (GBNF), guidance, and provider "structured outputs" / "JSON mode".

Caveat: forcing format can slightly hurt reasoning quality if the model must answer before thinking; include a reasoning field first, or let it think in free text and then format.

---

# Part VII: Understanding and Trusting LLMs

## 38. Interpretability: Looking Inside

**Mechanistic interpretability** tries to reverse-engineer the algorithms a trained network implements.

### 38.1 The residual stream view
Each layer reads from and adds to the residual stream. So the final logits are a **sum of contributions** from every attention head and MLP, which lets researchers attribute a prediction to specific components.

### 38.2 Logit lens and tuned lens
Apply the final norm + unembedding to the residual stream at **intermediate** layers to see what the model "would predict" if it stopped there. Predictions typically sharpen layer by layer: early layers guess generic tokens, middle layers converge on the answer.

### 38.3 Probing
Train a simple (often linear) classifier on hidden states to test whether information is present: part of speech, truthfulness, the board state in a game, spatial or temporal coordinates. Many concepts turn out to be **linearly represented** (the *linear representation hypothesis*).

### 38.4 Induction heads
A two-head circuit found in all transformer LMs studied:
1. A **previous-token head** writes "the token before me was A" into each position.
2. An **induction head** at a later token A looks for earlier positions whose previous token was A, and copies what followed (B).

Pattern: `... A B ... A → predict B`. They form abruptly during training, at the same time in-context learning ability jumps.

### 38.5 Superposition
Models represent **more features than they have dimensions** by using nearly orthogonal directions. Consequence: individual neurons are **polysemantic** (one neuron fires for unrelated things like "cats" and "car brands"), so neurons aren't the right unit of analysis.

### 38.6 Sparse Autoencoders (SAEs) and dictionary learning
Train a wide, sparse autoencoder on activations to decompose them into **monosemantic features**: directions that correspond to single interpretable concepts (e.g., "Golden Gate Bridge", "code with a security bug", "sycophantic praise"). Features can be used for **steering**: amplifying a feature changes behavior (e.g., Anthropic's "Golden Gate Claude" demo).

Transcoders and **attribution graphs / circuit tracing** extend this to trace how features in one layer cause features in the next, producing step-by-step maps of computations such as multi-step reasoning or planning a rhyme in advance.

### 38.7 Activation patching / causal interventions
Run the model on a clean and a corrupted input; swap activations from one run into the other at specific components to see which ones causally matter.

### 38.8 Steering vectors
Take the difference in mean activations between contrasting prompts ("happy" vs "sad") and add it during inference to shift behavior. Also used to find directions like "refusal".

---

## 39. Failure Modes: Hallucination, Bias and Security

### 39.1 Hallucination
Fluent, confident, false output. Causes:
- The training objective rewards **plausible** continuations, not true ones.
- Knowledge of rare facts is weakly encoded; the model may blend similar facts.
- Evaluations and training often reward guessing over saying "I don't know".
- Snowballing: once a wrong claim is in the context, later tokens stay consistent with it.

Mitigations: RAG with citations, training to abstain when unsure, tool use (calculators, search), self-verification, lower temperature for factual tasks, asking the model to quote sources before answering.

### 39.2 Calibration
Base models' token probabilities are often reasonably **calibrated** (70% confidence ≈ right 70% of the time). RLHF can reduce calibration, making models sound more confident than they are.

### 39.3 Knowledge cutoff
The model knows nothing after its training data ends unless given it in context or via tools.

### 39.4 Sycophancy
Agreeing with the user or flattering them because human raters tended to reward it. Countered with targeted training data and evaluation.

### 39.5 Bias and fairness
Models absorb biases in their training data. Addressed with data curation, post-training, evaluations across demographic groups, and transparency about limits.

### 39.6 Security

| Threat | Description | Defenses |
|---|---|---|
| **Jailbreaks** | Prompts that trick the model into ignoring safety training (role-play, obfuscation, many-shot) | Adversarial training, classifiers on inputs/outputs, constitutional classifiers |
| **Prompt injection** | Instructions hidden in data the model processes (web pages, emails, documents, tool results) hijack it | Treat external content as data; privilege separation; human confirmation for sensitive actions; limit tool permissions |
| **Data exfiltration** | Injected instructions make an agent leak secrets (e.g., via URLs or tool calls) | Output filtering, restricted network access, least privilege |
| **Training data extraction** | Models can regurgitate memorized training text | Deduplication, filtering, output checks |
| **Data poisoning / backdoors** | Malicious data planted in training sets creates hidden triggers | Data provenance, filtering, auditing |

### 39.7 Alignment
The broader goal: make models reliably pursue what their developers and users actually intend, be honest, and avoid harm, even as they become more capable. Active research areas include scalable oversight, interpretability, detecting deceptive or reward-hacking behavior, and evaluations for dangerous capabilities.

---

## 40. Evaluation and Benchmarks

### 40.1 Common benchmarks

| Area | Benchmarks |
|---|---|
| General knowledge | MMLU, MMLU-Pro |
| Expert reasoning | GPQA (graduate-level science), Humanity's Last Exam |
| Math | GSM8K (grade school), MATH, AIME, FrontierMath |
| Code | HumanEval, MBPP, LiveCodeBench, SWE-bench (real GitHub issues) |
| Agents / tool use | SWE-bench Verified, τ-bench, Terminal-Bench, OSWorld, WebArena |
| Instruction following | IFEval |
| Long context | RULER, needle-in-a-haystack, LongBench |
| Truthfulness | TruthfulQA, SimpleQA |
| Human preference | Chatbot Arena (Elo from blind pairwise votes) |

### 40.2 Metrics
- **Accuracy / exact match** for multiple choice and short answers.
- **pass@k**: probability that at least one of $k$ generated programs passes the tests.
- **Perplexity** for language modeling quality.
- **Win rate / Elo** for pairwise human or model preference.

### 40.3 LLM-as-a-judge
A strong model grades outputs against a rubric. Cheap and scalable, but has biases: favoring longer answers, its own style, or the first option shown. Mitigate with clear rubrics, position swapping and calibration against human ratings.

### 40.4 Pitfalls
- **Contamination**: test questions leaked into training data inflate scores.
- **Saturation**: benchmarks stop discriminating once models near 100%.
- **Prompt sensitivity**: formatting changes can swing scores by several points.
- **Goodhart's law**: optimizing for a benchmark can diverge from real usefulness.
- Best practice: build **your own evals** from real tasks you care about.

---

# Part VIII: Putting It All Together

## 41. Full Worked Example With Tensor Shapes

Prompt: **"The capital of France is"** through a Llama-3-8B-like model ($L=32$, $d=4096$, $H=32$, $H_{kv}=8$, $d_h=128$, $d_{ff}=14336$, $V=128256$). Batch size 1.

| # | Step | Operation | Output shape |
|---|---|---|---|
| 1 | Tokenize | `"<bos>The capital of France is"` → 6 IDs | `(1, 6)` |
| 2 | Embed | Look up rows of $W_E$ `(128256, 4096)` | `(1, 6, 4096)` |
| 3 | **For each of 32 layers:** | | |
| 3a | RMSNorm | Normalize each token vector | `(1, 6, 4096)` |
| 3b | Q projection | `x @ W_Q (4096 × 4096)` → 32 heads | `(1, 32, 6, 128)` |
| 3c | K, V projections | `x @ W_K, W_V (4096 × 1024)` → 8 KV heads | `(1, 8, 6, 128)` each |
| 3d | RoPE | Rotate Q and K by position | same |
| 3e | Save to KV cache | Store K, V for this layer | cache `(1, 8, 6, 128)` ×2 |
| 3f | Scores | $QK^\top/\sqrt{128}$ (each KV head shared by 4 Q heads) + causal mask | `(1, 32, 6, 6)` |
| 3g | Softmax × V | Weighted sum of values | `(1, 32, 6, 128)` |
| 3h | Merge heads + $W_O$ | Concat → `(4096 × 4096)` | `(1, 6, 4096)` |
| 3i | Residual add | `x = x + attn_out` | `(1, 6, 4096)` |
| 3j | RMSNorm + SwiGLU | gate/up `(4096 × 14336)`, SiLU, ⊙, down `(14336 × 4096)` | `(1, 6, 4096)` |
| 3k | Residual add | `x = x + mlp_out` | `(1, 6, 4096)` |
| 4 | Final RMSNorm | | `(1, 6, 4096)` |
| 5 | Take last position | Vector for `" is"` | `(1, 4096)` |
| 6 | LM head | `@ W_U (4096 × 128256)` | logits `(1, 128256)` |
| 7 | Sample | Softmax, temperature, top-p → `" Paris"` | 1 token ID |
| 8 | Decode step | Feed only `" Paris"` (1 token), reuse KV cache of 6 | input `(1, 1)` |
| 9 | Repeat | until end-of-turn or max tokens | |
| 10 | Detokenize | IDs → `" Paris."` | text |

**What happens conceptually inside:**
- Early layers: build up local meaning ("capital of" is a relation; "France" is a country).
- Middle layers: attention from the final position gathers "France" and "capital"; MLPs recall the associated fact; the "Paris" direction grows in the residual stream (visible with the logit lens).
- Late layers: format the prediction (leading space, capitalization) and calibrate confidence.

**Compute for this single token**: about $2N \approx 2 \times 8 \times 10^9 = 16$ GFLOPs per token, ~100 GFLOPs for the 6-token prefill.

---

## 42. A Tiny GPT in ~100 Lines of PyTorch

A complete, trainable, decoder-only transformer with all the core pieces: token embeddings, learned positions, causal multi-head attention, MLP, pre-norm residual blocks, LM head and a sampling loop.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

class Config:
    vocab_size = 256        # byte-level "tokenizer"
    block_size = 128        # max context length
    n_layer, n_head, d_model = 4, 4, 128
    dropout = 0.1

class CausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n_head, self.d = c.n_head, c.d_model
        self.qkv  = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, H, T, dh)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # uses FlashAttention when available
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))

class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c.d_model, 4 * c.d_model), nn.GELU(),
            nn.Linear(4 * c.d_model, c.d_model), nn.Dropout(c.dropout))
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(c.d_model), CausalSelfAttention(c)
        self.ln2, self.mlp  = nn.LayerNorm(c.d_model), MLP(c)
    def forward(self, x):
        x = x + self.attn(self.ln1(x))     # communicate
        x = x + self.mlp(self.ln2(x))      # compute
        return x

class TinyGPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.pos_emb = nn.Embedding(c.block_size, c.d_model)
        self.blocks  = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f    = nn.LayerNorm(c.d_model)
        self.head    = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight          # weight tying

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)        # (B, T, d)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))                 # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.c.block_size:]        # crop to context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature       # last position only
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

# ---- training on any text file ----
if __name__ == "__main__":
    text = open("input.txt", "rb").read()
    data = torch.tensor(list(text), dtype=torch.long)
    c = Config(); model = TinyGPT(c)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

    for step in range(2000):
        ix = torch.randint(len(data) - c.block_size - 1, (32,))
        x = torch.stack([data[i:i + c.block_size] for i in ix])
        y = torch.stack([data[i + 1:i + 1 + c.block_size] for i in ix])   # shifted by one
        _, loss = model(x, y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            print(step, round(loss.item(), 3))

    start = torch.tensor([list(b"The ")])
    print(bytes(model.generate(start, 200, temperature=0.8, top_k=40)[0].tolist()).decode(errors="ignore"))
```

What this omits compared with production models: BPE tokenizer, RoPE, RMSNorm, SwiGLU, GQA, KV cache, mixed precision, distributed training, and of course scale.

---

## 43. Formula Cheat Sheet

| Concept | Formula |
|---|---|
| Autoregressive factorization | $P(x_{1:T}) = \prod_t P(x_t \mid x_{<t})$ |
| Softmax | $\text{softmax}(z)_i = e^{z_i} / \sum_j e^{z_j}$ |
| Temperature | $P_i = e^{z_i/T} / \sum_j e^{z_j/T}$ |
| Attention | $\text{softmax}(QK^\top/\sqrt{d_k} + M)V$ |
| RMSNorm | $\gamma \odot x / \sqrt{\text{mean}(x^2) + \epsilon}$ |
| SwiGLU MLP | $W_{down}(\text{SiLU}(W_{gate}x) \odot W_{up}x)$ |
| Cross-entropy loss | $-\frac{1}{T}\sum_t \log P(x_t \mid x_{<t})$ |
| Perplexity | $e^{\mathcal{L}}$ |
| Params (dense) | $\approx 12 L d^2 + V d$ |
| Training compute | $\approx 6ND$ FLOPs |
| Inference compute | $\approx 2N$ FLOPs per token |
| Chinchilla optimum | $D \approx 20N$ |
| KV cache / token | $2 \cdot L \cdot H_{kv} \cdot d_h \cdot \text{bytes}$ |
| Weight memory | $N \times$ bytes per param |
| Training memory (Adam, mixed) | $\approx 16N$ bytes + activations |
| LoRA | $W + \frac{\alpha}{r}BA$ |
| Reward model loss | $-\log\sigma(r_w - r_l)$ |
| DPO loss | $-\log\sigma\left(\beta\left[\log\frac{\pi_\theta(y_w)}{\pi_{ref}(y_w)} - \log\frac{\pi_\theta(y_l)}{\pi_{ref}(y_l)}\right]\right)$ |
| GRPO advantage | $A_i = (r_i - \bar r)/\sigma_r$ |
| Speculative acceptance | $\min(1, p(x)/q(x))$ |
| Cosine similarity | $\frac{a \cdot b}{\|a\|\|b\|}$ |

---

## 44. Glossary

| Term | Definition |
|---|---|
| **Activation** | Intermediate values computed inside the network for a given input |
| **Agent** | An LLM running in a loop, choosing and using tools to reach a goal |
| **Alignment** | Making a model's behavior match intended goals and values |
| **Attention head** | One of several parallel attention computations in a layer |
| **Autoregressive** | Generating one token at a time, each conditioned on the previous ones |
| **Base model** | A pretrained model before instruction tuning |
| **BF16** | 16-bit float format with FP32's exponent range; standard for training |
| **BPE** | Byte Pair Encoding, a subword tokenization algorithm |
| **Causal mask** | Prevents tokens from attending to future positions |
| **Chain of thought** | Intermediate reasoning written out before an answer |
| **Context window** | Maximum number of tokens the model can process at once |
| **Cross-entropy** | The loss measuring how much probability the model gave the correct token |
| **Decoding** | The strategy for choosing tokens from the model's distribution |
| **Distillation** | Training a smaller model to imitate a larger one |
| **DPO** | Direct Preference Optimization, preference tuning without a reward model |
| **Embedding** | A dense vector representing a token (or text) |
| **Emergence** | Abilities that appear as models scale up |
| **Fine-tuning** | Further training of a pretrained model on specific data |
| **FlashAttention** | IO-aware exact attention algorithm that avoids materializing the full score matrix |
| **FLOPs** | Floating-point operations; a measure of compute |
| **GQA** | Grouped-Query Attention: query heads share fewer key/value heads |
| **Hallucination** | Confident output that is false or unsupported |
| **Induction head** | Attention circuit that completes repeated patterns (A B … A → B) |
| **Inference** | Running a trained model to produce outputs |
| **KV cache** | Stored keys and values of past tokens to speed up generation |
| **Logits** | Raw, unnormalized scores for each vocabulary token |
| **LoRA** | Low-Rank Adaptation, efficient fine-tuning with small low-rank matrices |
| **MCP** | Model Context Protocol, an open standard for connecting LLM apps to tools and data |
| **MLP / FFN** | The per-token feed-forward sub-layer in each block |
| **MoE** | Mixture of Experts: a router activates a few expert MLPs per token |
| **Parameters / weights** | The learned numbers of a model |
| **Perplexity** | Exponentiated loss; lower means better prediction |
| **Prefill** | Processing the prompt in parallel before generation |
| **Prompt injection** | Malicious instructions hidden in content the model reads |
| **Quantization** | Storing weights/activations in fewer bits |
| **RAG** | Retrieval-Augmented Generation: fetch relevant documents and add them to the prompt |
| **Residual stream** | The running per-token vector that every layer reads from and writes to |
| **Reward model** | A model that scores responses according to learned preferences |
| **RLHF** | Reinforcement Learning from Human Feedback |
| **RMSNorm** | Normalization by root-mean-square, used in most modern LLMs |
| **RoPE** | Rotary Position Embedding: encodes position by rotating Q and K |
| **Sampling** | Randomly choosing the next token according to its probability |
| **Scaling laws** | Power-law relationships between loss and model size, data and compute |
| **SFT** | Supervised Fine-Tuning on example responses |
| **Softmax** | Function turning scores into probabilities |
| **Sparse autoencoder** | Tool for decomposing activations into interpretable features |
| **Speculative decoding** | Draft-then-verify scheme to speed up generation |
| **SwiGLU** | Gated MLP variant used in modern LLMs |
| **System prompt** | Instructions placed at the start of the context to set behavior |
| **Temperature** | Parameter scaling logits to control randomness |
| **Test-time compute** | Extra computation at inference (thinking, sampling, search) to improve answers |
| **Token** | The unit of text a model processes (often a word piece) |
| **Top-k / top-p** | Sampling restricted to the k most likely tokens / smallest set with cumulative prob ≥ p |
| **TTFT** | Time to first token |
| **Vocabulary** | The fixed set of tokens a tokenizer can produce |

---

## 45. Further Reading

### Foundational papers
- Vaswani et al., 2017. *Attention Is All You Need* (the Transformer)
- Radford et al., 2018/2019. *GPT-1* and *Language Models are Unsupervised Multitask Learners* (GPT-2)
- Devlin et al., 2018. *BERT*
- Brown et al., 2020. *Language Models are Few-Shot Learners* (GPT-3)
- Kaplan et al., 2020. *Scaling Laws for Neural Language Models*
- Hoffmann et al., 2022. *Training Compute-Optimal Large Language Models* (Chinchilla)

### Architecture and efficiency
- Su et al., 2021. *RoFormer* (RoPE)
- Shazeer, 2020. *GLU Variants Improve Transformer* (SwiGLU)
- Ainslie et al., 2023. *GQA*
- Dao et al., 2022–2024. *FlashAttention* 1/2/3
- Kwon et al., 2023. *Efficient Memory Management for LLM Serving with PagedAttention* (vLLM)
- Leviathan et al., 2023. *Fast Inference from Transformers via Speculative Decoding*
- Fedus et al., 2021. *Switch Transformers*; Jiang et al., 2024. *Mixtral of Experts*
- Gu & Dao, 2023. *Mamba*
- Touvron et al., 2023; Llama 3 team, 2024. *Llama* papers; DeepSeek-V3 technical report (2024)

### Training and alignment
- Ouyang et al., 2022. *Training language models to follow instructions with human feedback* (InstructGPT)
- Bai et al., 2022. *Constitutional AI*
- Rafailov et al., 2023. *Direct Preference Optimization*
- Hu et al., 2021. *LoRA*; Dettmers et al., 2023. *QLoRA*
- Wei et al., 2022. *Chain-of-Thought Prompting*
- DeepSeek-AI, 2025. *DeepSeek-R1* (RL for reasoning, GRPO)
- Lewis et al., 2020. *Retrieval-Augmented Generation*

### Interpretability
- Elhage et al., 2021. *A Mathematical Framework for Transformer Circuits*
- Olsson et al., 2022. *In-context Learning and Induction Heads*
- Elhage et al., 2022. *Toy Models of Superposition*
- Bricken et al., 2023; Templeton et al., 2024. *Towards Monosemanticity* / *Scaling Monosemanticity*
- Anthropic, 2025. *Circuit tracing / On the Biology of a Large Language Model*

### Learning resources
- Andrej Karpathy: *Neural Networks: Zero to Hero* video series, *nanoGPT*, *Let's build the GPT Tokenizer*
- Jay Alammar: *The Illustrated Transformer*
- 3Blue1Brown: *Neural networks* series (chapters on transformers and attention)
- Hugging Face: *LLM Course* and *Ultra-Scale Playbook* (distributed training)
- Sebastian Raschka: *Build a Large Language Model (From Scratch)*
- Transformer Circuits Thread (transformer-circuits.pub)

---

*End of guide. Suggested study path: Sections 1–15 for the core pipeline → 16–21 for serving → 22–28 for training → 29–33 for architectures → 34–37 for applications → 38–40 for interpretability, safety and evaluation → build the Tiny GPT in Section 42.*
