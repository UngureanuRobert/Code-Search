# httpx at 26d48e0634e6

75 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 48.0% | 49.3% | 49.3% | 0.484 | 5 |
| keyword | 32.0% | 54.7% | 69.3% | 0.416 | 10 |
| semantic | 48.0% | 85.3% | 92.0% | 0.636 | 75 |
| hybrid | 65.3% | 88.0% | 98.7% | 0.751 | 93 |
| hybrid + rerank | 78.7% | 92.0% | 98.7% | 0.851 | 7351 |

Recall@10 by question category:

| Category | Questions | symbol | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|---:|
| name | 12 | 100% | 83% | 92% | 100% | 100% |
| hard-name | 16 | 100% | 62% | 81% | 100% | 100% |
| question-with-name | 11 | 82% | 82% | 100% | 100% | 100% |
| text | 26 | 0% | 54% | 92% | 96% | 96% |
| docs | 10 | 0% | 90% | 100% | 100% | 100% |
