# History search on httpx: time per stage

72 questions.

| Stage | Ran for | Mean ms | Median ms | Slowest ms | Share of the time |
|---|---:|---:|---:|---:|---:|
| keyword search | 72 | 8.1 | 8.0 | 11.4 | 0.1% |
| embed question | 72 | 134.6 | 133.4 | 208.4 | 1.2% |
| vector search | 72 | 11.8 | 9.6 | 28.2 | 0.1% |
| symbol search | 72 | 6.1 | 0.2 | 25.0 | 0.1% |
| fusion | 72 | 0.1 | 0.1 | 0.1 | 0.0% |
| rerank | 72 | 11518.4 | 11409.4 | 14012.6 | 98.6% |

Mean time per question: 11,679 ms.
