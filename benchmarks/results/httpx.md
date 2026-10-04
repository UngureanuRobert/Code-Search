# httpx at 26d48e0634e6

75 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 48.0% | 49.3% | 49.3% | 0.484 | 3 |
| keyword | 32.0% | 53.3% | 68.0% | 0.417 | 13 |
| semantic | 48.0% | 85.3% | 92.0% | 0.636 | 72 |
| hybrid | 70.7% | 85.3% | 98.7% | 0.781 | 87 |
| hybrid + rerank | 78.7% | 92.0% | 98.7% | 0.851 | 7627 |

Recall@10 by question category:

| Category | Questions | symbol | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|---:|
| name | 12 | 100% | 92% | 92% | 100% | 100% |
| hard-name | 16 | 100% | 56% | 81% | 100% | 100% |
| question-with-name | 11 | 82% | 73% | 100% | 100% | 100% |
| text | 26 | 0% | 58% | 92% | 96% | 96% |
| docs | 10 | 0% | 80% | 100% | 100% | 100% |
