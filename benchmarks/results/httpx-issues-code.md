# httpx at 26d48e0634e6

81 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 16.0% | 21.0% | 22.2% | 0.183 | 39 |
| keyword | 6.2% | 14.8% | 24.7% | 0.107 | 6 |
| semantic | 18.5% | 38.3% | 50.6% | 0.271 | 618 |
| hybrid | 22.2% | 40.7% | 51.9% | 0.306 | 667 |
| hybrid + rerank | 21.0% | 50.6% | 64.2% | 0.340 | 15083 |

Recall@10 by question category:

| Category | Questions | symbol | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|---:|
| report | 81 | 22% | 25% | 51% | 52% | 64% |
