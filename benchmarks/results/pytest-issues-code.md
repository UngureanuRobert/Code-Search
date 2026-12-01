# pytest at 67b5a463f2d6

342 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 5.6% | 11.7% | 12.9% | 0.077 | 183 |
| keyword | 8.5% | 18.1% | 24.0% | 0.126 | 22 |
| semantic | 12.0% | 26.3% | 32.5% | 0.177 | 60 |
| hybrid | 16.7% | 35.7% | 43.6% | 0.247 | 308 |
| hybrid + rerank | 22.5% | 38.9% | 48.0% | 0.292 | 3046 |

Recall@10 by question category:

| Category | Questions | symbol | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|---:|
| report | 342 | 13% | 24% | 32% | 44% | 48% |
