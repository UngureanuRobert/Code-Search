# httpx at 26d48e0634e6

75 questions.

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | ms / query |
|---|---:|---:|---:|---:|---:|
| symbol | 48.0% | 49.3% | 49.3% | 0.484 | 5 |
| keyword | 29.3% | 53.3% | 64.0% | 0.391 | 16 |
| semantic | 46.7% | 81.3% | 88.0% | 0.609 | 112 |
| hybrid | 65.3% | 85.3% | 97.3% | 0.747 | 129 |
| hybrid + rerank | 77.3% | 90.7% | 97.3% | 0.837 | 6943 |

Recall@10 by question category:

| Category | Questions | symbol | keyword | semantic | hybrid | hybrid + rerank |
|---|---:|---:|---:|---:|---:|---:|
| name | 12 | 100% | 92% | 92% | 100% | 100% |
| hard-name | 16 | 100% | 44% | 69% | 100% | 100% |
| question-with-name | 11 | 82% | 73% | 100% | 100% | 100% |
| text | 26 | 0% | 58% | 88% | 92% | 92% |
| docs | 10 | 0% | 70% | 100% | 100% | 100% |
