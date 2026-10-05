# Code search on httpx: time per stage

75 questions.

| Stage | Ran for | Mean ms | Median ms | Slowest ms | Share of the time |
|---|---:|---:|---:|---:|---:|
| classify | 75 | 0.0 | 0.0 | 0.1 | 0.0% |
| symbol search | 75 | 6.4 | 7.2 | 32.3 | 0.1% |
| keyword search | 75 | 7.9 | 7.9 | 23.2 | 0.1% |
| embed question | 75 | 86.0 | 90.7 | 192.1 | 1.2% |
| vector search | 75 | 8.9 | 9.2 | 17.7 | 0.1% |
| fusion | 75 | 0.2 | 0.3 | 0.3 | 0.0% |
| rerank | 47 | 11209.1 | 11197.0 | 14621.1 | 98.5% |

Mean time per question: 7,134 ms.
