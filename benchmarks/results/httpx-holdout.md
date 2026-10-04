# httpx at 26d48e0634e6

34 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 50.0% | 50.0% | 50.0% | 0.500 | 5 |
| keyword | 35.3% | 61.8% | 67.6% | 0.464 | 11 |
| semantic | 47.1% | 76.5% | 85.3% | 0.612 | 100 |
| hybrid | 70.6% | 91.2% | 97.1% | 0.790 | 119 |
| hybrid + rerank | 79.4% | 94.1% | 97.1% | 0.860 | 6797 |

Recall@10 by question category:

| Category | Questions | symbol | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|---:|
| name | 5 | 100% | 60% | 80% | 100% | 100% |
| hard-name | 7 | 100% | 43% | 100% | 100% | 100% |
| question-with-name | 6 | 83% | 100% | 100% | 100% | 100% |
| text | 10 | 0% | 60% | 70% | 90% | 90% |
| docs | 6 | 0% | 83% | 83% | 100% | 100% |
