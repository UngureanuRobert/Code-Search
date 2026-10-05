# httpx at 26d48e0634e6

81 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 16.0% | 21.0% | 22.2% | 0.183 | 37 |
| keyword | 6.2% | 14.8% | 24.7% | 0.107 | 7 |
| semantic | 18.5% | 38.3% | 50.6% | 0.271 | 540 |
| hybrid | 21.0% | 40.7% | 49.4% | 0.282 | 1069 |
| hybrid + rerank | 13.6% | 42.0% | 56.8% | 0.261 | 23836 |

Recall@10 by question category:

| Category | Questions | symbol | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|---:|
| report | 81 | 22% | 25% | 51% | 49% | 57% |
