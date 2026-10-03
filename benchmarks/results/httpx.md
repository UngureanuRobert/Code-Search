# httpx at 26d48e0634e6

75 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 48.0% | 49.3% | 49.3% | 0.484 | 4 |
| keyword | 32.0% | 56.0% | 72.0% | 0.427 | 13 |
| semantic | 40.0% | 80.0% | 82.7% | 0.567 | 92 |
| hybrid | 62.7% | 82.7% | 93.3% | 0.722 | 108 |
| hybrid + rerank | 73.3% | 88.0% | 94.7% | 0.801 | 7793 |

Recall@10 by question category:

| Category | Questions | symbol | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|---:|
| name | 12 | 100% | 92% | 100% | 100% | 100% |
| hard-name | 16 | 100% | 50% | 69% | 100% | 100% |
| question-with-name | 11 | 82% | 82% | 100% | 82% | 100% |
| text | 26 | 0% | 65% | 88% | 92% | 92% |
| docs | 10 | 0% | 90% | 50% | 90% | 80% |
