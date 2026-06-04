# rag-evaluation-using-RAGAS
Evaluate a Retrieval-Augmented Generation (RAG) system using RAGAS with LangChain and an open-source LLM. Assess retrieval and generation quality through metrics such as faithfulness, answer relevance, context precision, and context recall to measure and improve the accuracy, reliability, and effectiveness of the RAG pipeline.
# 📚 RAG Evaluation with RAGAS

A complete, beginner-friendly implementation of **RAG (Retrieval Augmented Generation) evaluation** using the **RAGAS framework** — covering all 7 evaluation metrics with line-by-line explanations.

---

## 📌 Table of Contents

- [What is RAG?](#what-is-rag)
- [What is RAGAS?](#what-is-ragas)
- [How RAG + RAGAS Work Together](#how-rag--ragas-work-together)
- [Project Structure](#project-structure)
- [Prerequisites & Installation](#prerequisites--installation)
- [Required Data Columns](#required-data-columns)
- [All 7 RAGAS Metrics Explained](#all-7-ragas-metrics-explained)
- [Code Walkthrough — Step by Step](#code-walkthrough--step-by-step)
- [How to Run](#how-to-run)
- [Understanding the Output](#understanding-the-output)
- [Score Interpretation Guide](#score-interpretation-guide)
- [What to Fix When Scores Are Low](#what-to-fix-when-scores-are-low)
- [Common Errors & Fixes](#common-errors--fixes)
- [Key Concepts Glossary](#key-concepts-glossary)

---

## What is RAG?

**RAG = Retrieval Augmented Generation**

RAG is a technique where an LLM (AI model) does **not answer from memory alone**. Instead, it:

```
User Question
     │
     ▼
┌─────────────┐      ┌──────────────────┐      ┌──────────────┐
│  Retriever  │ ───► │ Retrieved Context│ ───► │  LLM Answer  │
│ (finds docs)│      │  (relevant text) │      │  (generator) │
└─────────────┘      └──────────────────┘      └──────────────┘
```

1. **Retriever** searches a document store for relevant chunks
2. **Context** (the retrieved documents) is passed to the LLM
3. **LLM** generates a grounded answer based on the context

This reduces hallucination and keeps answers factual.

---

## What is RAGAS?

**RAGAS = RAG Assessment**

RAGAS is an open-source Python framework that **automatically grades your RAG pipeline** across multiple dimensions. Think of it as a teacher that reviews your RAG system's outputs and gives scores from `0.0` (poor) to `1.0` (perfect).

- **GitHub:** https://github.com/explodinggradients/ragas
- **Docs:** https://docs.ragas.io
- **Scores range:** `0.0` → `1.0` for all metrics

RAGAS internally uses an LLM (like GPT-4o) as a judge to evaluate quality.

---

## How RAG + RAGAS Work Together

```
Your RAG System Output
        │
        ├── question      (what the user asked)
        ├── answer        (what your RAG replied)
        ├── contexts      (what the retriever fetched)
        └── ground_truth  (the correct ideal answer)
                │
                ▼
          RAGAS evaluate()
                │
    ┌───────────┴────────────┐
    │   7 metrics computed   │
    └───────────┬────────────┘
                │
                ▼
        Scores per metric
        (0.0 to 1.0 each)
```

---

## Project Structure

```
rag-ragas-evaluation/
│
├── rag_evaluation_ragas.py   ← Main evaluation script (fully commented)
└── README.md                 ← This file
```

---

## Prerequisites & Installation

### Python Version
Python **3.8 or higher** is required.

### Install all dependencies

```bash
pip install ragas langchain langchain-openai openai datasets pandas
```

### Dependency Overview

| Package | Purpose |
|---|---|
| `ragas` | The evaluation framework |
| `langchain` | LLM orchestration layer |
| `langchain-openai` | OpenAI integration for LangChain |
| `openai` | OpenAI API client |
| `datasets` | HuggingFace Dataset format (required by RAGAS) |
| `pandas` | Display results as a table |

### OpenAI API Key

RAGAS uses an LLM internally as a judge. You need an OpenAI API key:

```python
import os
os.environ["OPENAI_API_KEY"] = "sk-your-api-key-here"
```

Or set it in your terminal before running:

```bash
export OPENAI_API_KEY="sk-your-api-key-here"   # macOS/Linux
set OPENAI_API_KEY=sk-your-api-key-here         # Windows CMD
```

---

## Required Data Columns

RAGAS requires your evaluation data in a specific format with **4 columns**:

| Column | Type | Description | Example |
|---|---|---|---|
| `question` | `str` | The user's question | `"What is the capital of France?"` |
| `answer` | `str` | Your RAG system's generated answer | `"The capital of France is Paris."` |
| `contexts` | `List[str]` | List of retrieved document chunks | `["France is in Europe. Its capital is Paris."]` |
| `ground_truth` | `str` | The correct ideal answer (gold standard) | `"Paris is the capital of France."` |

> **Note:** `contexts` must be a **list of strings**, even if you only retrieved one chunk. Example: `["chunk 1", "chunk 2"]`

---

## All 7 RAGAS Metrics Explained

RAGAS evaluates your RAG pipeline from two angles: **Generation Quality** and **Retrieval Quality**.

```
RAG Pipeline
     │
     ├─── RETRIEVAL side ──── Context Recall
     │                        Context Precision
     │                        Context Relevancy
     │
     └─── GENERATION side ─── Faithfulness
                               Answer Relevancy
                               Answer Correctness
                               Answer Similarity
```

---

### 1. 🔒 Faithfulness

**Question it answers:** *Did the LLM hallucinate, or stick to the retrieved context?*

- **High score** → Everything in the answer is supported by the retrieved context
- **Low score** → The LLM made up facts not found in the retrieved documents
- **Required columns:** `question`, `answer`, `contexts`

```
Context: "Paris is the capital of France."
Answer:  "Paris is the capital. It has a population of 2 million."  ← "2 million" not in context = hallucination
Faithfulness score: LOW ❌
```

---

### 2. 🎯 Answer Relevancy

**Question it answers:** *Did the answer actually address what was asked?*

- **High score** → The answer directly and completely responds to the question
- **Low score** → The answer went off-topic, was vague, or included irrelevant content
- **Required columns:** `question`, `answer`

```
Question: "What is photosynthesis?"
Answer:   "Plants are green."   ← doesn't answer the question
Relevancy score: LOW ❌
```

---

### 3. 📥 Context Recall

**Question it answers:** *Did the retriever find ALL the information needed to answer correctly?*

- **High score** → The retrieved context contains everything required to produce the ground truth
- **Low score** → Key pieces of information were missing from the retrieved documents
- **Required columns:** `question`, `contexts`, `ground_truth`

```
Ground Truth: "Bell invented the telephone in 1876."
Context:      "Bell was a scientist."   ← missing "1876" detail
Context Recall: LOW ❌ (retriever missed important info)
```

---

### 4. 🔍 Context Precision

**Question it answers:** *Was the retrieved context high quality, or full of irrelevant noise?*

- **High score** → Every retrieved chunk was useful and relevant to answering the question
- **Low score** → Many retrieved chunks were irrelevant or noisy
- **Required columns:** `question`, `contexts`, `ground_truth`

```
Question: "What is photosynthesis?"
Retrieved: ["Photosynthesis converts sunlight.", "Dogs are mammals.", "The sky is blue."]
Context Precision: LOW ❌ (2 out of 3 chunks are irrelevant)
```

---

### 5. ✅ Answer Correctness

**Question it answers:** *Is the final answer factually correct compared to the ground truth?*

- **High score** → The generated answer matches the ground truth in facts and content
- **Low score** → The generated answer contains wrong or missing facts
- **Required columns:** `answer`, `ground_truth`

```
Ground Truth: "Bell invented the telephone in 1876."
Answer:       "Edison invented the telephone."
Correctness: LOW ❌ (wrong inventor)
```

---

### 6. 🔗 Answer Similarity

**Question it answers:** *Do the answer and ground truth mean the same thing, even with different words?*

This uses **semantic embeddings** (vector similarity), not exact word matching. So paraphrases can score high.

- **High score** → Answer and ground truth are semantically equivalent
- **Low score** → Answer has a different meaning from the ground truth
- **Required columns:** `answer`, `ground_truth`

```
Ground Truth: "Paris is the capital of France."
Answer:       "France's capital city is Paris."
Similarity: HIGH ✅ (same meaning, different phrasing)
```

---

### 7. 🗂️ Context Relevancy

**Question it answers:** *Is the retrieved context relevant to the question asked?*

Similar to Context Precision but focuses on relevance **to the question** (not the ground truth).

- **High score** → Retrieved chunks are highly relevant to what was asked
- **Low score** → Retrieved chunks don't relate well to the question
- **Required columns:** `question`, `contexts`

```
Question: "Who invented the telephone?"
Context:  "The Eiffel Tower is in Paris."   ← completely unrelated
Context Relevancy: LOW ❌
```

---

### Metric Summary Table

| Metric | What It Evaluates | RAG Component | Needs Ground Truth? |
|---|---|---|---|
| Faithfulness | No hallucination | Generator | No |
| Answer Relevancy | On-topic answer | Generator | No |
| Context Recall | Retriever coverage | Retriever | Yes |
| Context Precision | Retriever quality | Retriever | Yes |
| Answer Correctness | Factual accuracy | Generator | Yes |
| Answer Similarity | Semantic match | Generator | Yes |
| Context Relevancy | Context quality | Retriever | No |

---

## Code Walkthrough — Step by Step

### Step 1 — Imports

```python
from datasets import Dataset
```
RAGAS only accepts data as a HuggingFace `Dataset` object. Think of it like a pandas DataFrame but in a format RAGAS understands.

```python
from ragas import evaluate
```
The single main function that runs all selected metrics against your dataset.

```python
from ragas.metrics import (faithfulness, answer_relevancy, context_recall,
                            context_precision, answer_correctness,
                            answer_similarity, context_relevancy)
```
Import each metric you want to use. Each is a pre-built scorer object.

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
```
RAGAS needs an LLM to judge quality and an embedding model for semantic similarity. We use OpenAI wrapped in LangChain adapters.

---

### Step 2 — API Key

```python
os.environ["OPENAI_API_KEY"] = "sk-your-api-key-here"
```
RAGAS calls OpenAI's API internally to judge answers. This key is required.

---

### Step 3 — Prepare Data

```python
data = {
    "question":     [...],   # User questions
    "answer":       [...],   # Your RAG system's answers
    "contexts":     [...],   # List of retrieved document chunks (list of lists)
    "ground_truth": [...],   # Correct ideal answers
}

dataset = Dataset.from_dict(data)
```
Convert the Python dict into a HuggingFace Dataset. The 4 column names are **fixed** — RAGAS looks for these exact names.

---

### Step 4 — Configure LLM & Embeddings

```python
llm = ChatOpenAI(model="gpt-4o", temperature=0)
```
`temperature=0` makes the LLM deterministic — gives the same evaluation result every run. Important for reproducible evaluations.

```python
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
```
Converts text into number vectors for semantic comparisons (used in Answer Similarity and Answer Relevancy).

```python
ragas_llm = LangchainLLMWrapper(llm)
ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)
```
These wrapper classes adapt LangChain objects to RAGAS's internal interface.

---

### Step 5 — Define Metrics

```python
metrics = [faithfulness, answer_relevancy, context_recall,
           context_precision, answer_correctness,
           answer_similarity, context_relevancy]
```
Pass a list of metric objects. You can include all 7 or just the ones relevant to your use case.

---

### Step 6 — Run Evaluation

```python
results = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=ragas_llm,
    embeddings=ragas_embeddings,
    raise_exceptions=False,
)
```

| Parameter | Description |
|---|---|
| `dataset` | Your HuggingFace Dataset with the 4 columns |
| `metrics` | List of metric objects to compute |
| `llm` | The judge LLM (wrapped) |
| `embeddings` | The embedding model (wrapped) |
| `raise_exceptions` | `False` = continue on errors; `True` = stop on first error |

---

### Step 7 — View Results

```python
results_df = results.to_pandas()
print(results_df)
```
Convert results to a pandas DataFrame to see per-sample scores for every metric.

```python
score = results["faithfulness"]   # Access overall average score for a metric
```
Access aggregate score by metric name as a dictionary key.

---

## How to Run

```bash
# 1. Clone or download the script
# 2. Install dependencies
pip install ragas langchain langchain-openai openai datasets pandas

# 3. Set your OpenAI API key
export OPENAI_API_KEY="sk-your-key-here"

# 4. Run the script
python rag_evaluation_ragas.py
```

---

## Understanding the Output

When the script runs, you'll see output like this:

```
✅ Dataset created successfully!
   Total samples: 3
   Columns: ['question', 'answer', 'contexts', 'ground_truth']

✅ LLM and Embeddings configured!

✅ 7 metrics configured!

🚀 Running RAGAS evaluation...

=======================================================
  📊 RAGAS EVALUATION RESULTS
=======================================================

📌 OVERALL AVERAGE SCORES (0.0 = bad, 1.0 = perfect):

  Faithfulness       (no hallucination)          [████████████████░░░░] 0.823
  Answer Relevancy   (on-topic answers)           [██████████████████░░] 0.912
  Context Recall     (retriever coverage)         [███████████████░░░░░] 0.750
  Context Precision  (retriever quality)          [████████████████████] 1.000
  Answer Correctness (factually right)            [██████████████░░░░░░] 0.710
  Answer Similarity  (semantic match)             [██████████████████░░] 0.931
  Context Relevancy  (retrieved context quality)  [████████████████████] 0.960

📋 PER-SAMPLE SCORES:
 question  faithfulness  answer_relevancy  ...
```

---

## Score Interpretation Guide

| Score Range | Rating | Meaning |
|---|---|---|
| `0.0 – 0.4` | ❌ Poor | Something is seriously wrong — needs major fixes |
| `0.4 – 0.7` | ⚠️ Fair | Works but has noticeable quality problems |
| `0.7 – 0.9` | ✅ Good | Working well — minor improvements possible |
| `0.9 – 1.0` | 🌟 Great | Excellent — production-ready quality |

---

## What to Fix When Scores Are Low

| Low Score | Root Cause | How to Fix |
|---|---|---|
| **Faithfulness** | LLM is hallucinating | Tighten system prompt; add "only use context" instruction; use smaller, focused context |
| **Answer Relevancy** | LLM going off-topic | Rewrite system prompt; reduce temperature; add explicit format instructions |
| **Context Recall** | Retriever missing key info | Increase `top_k` (retrieve more chunks); improve chunking strategy; use better embeddings |
| **Context Precision** | Too much irrelevant content retrieved | Use re-ranking; improve embedding model; reduce `top_k` |
| **Answer Correctness** | Factually wrong answers | Improve retrieval quality; use stronger LLM; verify your data |
| **Answer Similarity** | Semantically different answers | Check prompts; ensure context contains the right information |
| **Context Relevancy** | Retrieved content doesn't match question | Switch to a better embedding model; review chunking size |

---

## Common Errors & Fixes

### `ModuleNotFoundError: No module named 'ragas'`
```bash
pip install ragas
```

### `AuthenticationError: No API key provided`
```bash
export OPENAI_API_KEY="sk-your-key"
# or in code:
os.environ["OPENAI_API_KEY"] = "sk-your-key"
```

### `ValueError: contexts must be a list of lists`
Make sure contexts is a list of lists, not a list of strings:
```python
# ❌ Wrong
"contexts": ["France's capital is Paris."]

# ✅ Correct
"contexts": [["France's capital is Paris."]]
```

### `KeyError: 'ground_truth'`
Some metrics need `ground_truth`. Make sure it's present in your dataset or remove metrics that require it (context_recall, context_precision, answer_correctness, answer_similarity).

### Slow evaluation
Each sample requires multiple LLM calls. With 3 samples and 7 metrics, expect ~30–60 seconds. Use `gpt-4o-mini` to reduce cost and speed up:
```python
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
```

---

## Key Concepts Glossary

| Term | Meaning |
|---|---|
| **RAG** | Retrieval Augmented Generation — LLM answers using retrieved documents |
| **Retriever** | The component that searches and fetches relevant document chunks |
| **Generator** | The LLM that produces the final answer |
| **Context** | The document chunks retrieved by the retriever |
| **Ground Truth** | The correct, ideal answer used as a reference for comparison |
| **Hallucination** | When an LLM generates facts not supported by the source context |
| **Embeddings** | Numeric vector representations of text used for semantic similarity |
| **Semantic Similarity** | How close two texts are in meaning, regardless of exact wording |
| **HuggingFace Dataset** | A table-like data structure required by RAGAS to hold evaluation data |
| **LangchainLLMWrapper** | An adapter class that lets RAGAS use any LangChain LLM internally |
| **top_k** | Number of document chunks the retriever fetches per query |

---

## License

This project is for **educational purposes**. Feel free to use and modify it for your own RAG evaluation pipelines.
