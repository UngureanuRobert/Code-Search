# httpx at 26d48e0634e6

34 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 50.0% | 50.0% | 50.0% | 0.500 | 5 |
| keyword | 35.3% | 64.7% | 70.6% | 0.477 | 10 |
| semantic | 50.0% | 73.5% | 85.3% | 0.627 | 121 |
| hybrid | 73.5% | 91.2% | 94.1% | 0.807 | 136 |
| hybrid + rerank | 79.4% | 91.2% | 97.1% | 0.855 | 19589 |

Recall@10 by question category:

| Category | Questions | symbol | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|---:|
| name | 5 | 100% | 60% | 80% | 100% | 100% |
| hard-name | 7 | 100% | 43% | 100% | 100% | 100% |
| question-with-name | 6 | 83% | 100% | 100% | 100% | 100% |
| text | 10 | 0% | 60% | 70% | 80% | 90% |
| docs | 6 | 0% | 100% | 83% | 100% | 100% |
