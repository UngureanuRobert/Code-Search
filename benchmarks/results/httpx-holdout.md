# httpx at 26d48e0634e6

34 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 50.0% | 50.0% | 50.0% | 0.500 | 3 |
| keyword | 38.2% | 61.8% | 70.6% | 0.481 | 13 |
| semantic | 50.0% | 73.5% | 85.3% | 0.627 | 76 |
| hybrid | 73.5% | 94.1% | 94.1% | 0.805 | 90 |
| hybrid + rerank | 79.4% | 91.2% | 97.1% | 0.855 | 7132 |

Recall@10 by question category:

| Category | Questions | symbol | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|---:|
| name | 5 | 100% | 60% | 80% | 100% | 100% |
| hard-name | 7 | 100% | 43% | 100% | 100% | 100% |
| question-with-name | 6 | 83% | 100% | 100% | 100% | 100% |
| text | 10 | 0% | 60% | 70% | 80% | 90% |
| docs | 6 | 0% | 100% | 83% | 100% | 100% |
