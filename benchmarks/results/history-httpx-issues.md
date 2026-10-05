# History of httpx up to 26d48e0634e6

263 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| keyword | 25.9% | 47.1% | 52.9% | 0.348 | 8 |
| semantic | 38.0% | 65.8% | 74.5% | 0.500 | 490 |
| hybrid | 33.1% | 63.1% | 72.6% | 0.455 | 533 |
| hybrid + rerank | 50.6% | 75.7% | 80.6% | 0.611 | 14672 |

Recall@10 by question category:

| Category | Questions | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|
| report | 263 | 53% | 75% | 73% | 81% |
