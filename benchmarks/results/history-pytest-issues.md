# History of pytest up to 67b5a463f2d6

1194 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| keyword | 17.1% | 30.9% | 36.2% | 0.228 | 21 |
| semantic | 21.8% | 38.0% | 45.7% | 0.287 | 62 |
| hybrid | 26.4% | 43.6% | 51.3% | 0.342 | 201 |
| hybrid + rerank | 41.5% | 56.3% | 58.5% | 0.477 | 3898 |

Recall@10 by question category:

| Category | Questions | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|
| report | 1194 | 36% | 46% | 51% | 58% |
