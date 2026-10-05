# History of httpx up to 26d48e0634e6

72 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| keyword | 43.1% | 79.2% | 86.1% | 0.583 | 8 |
| semantic | 65.3% | 91.7% | 95.8% | 0.757 | 121 |
| hybrid | 68.1% | 91.7% | 94.4% | 0.777 | 165 |
| hybrid + rerank | 75.0% | 93.1% | 97.2% | 0.833 | 11716 |

Recall@10 by question category:

| Category | Questions | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|
| named | 28 | 79% | 93% | 89% | 93% |
| plain | 44 | 91% | 98% | 98% | 100% |
