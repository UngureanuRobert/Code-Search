# Reference graph of pytest at 36eed6b7b0eb, checked against Jedi

| Confidence | Agree | Disagree | Not checkable | Precision |
|---|---:|---:|---:|---:|
| local | 1895 | 139 | 317 | 93.2% |
| import | 2795 | 172 | 174 | 94.2% |
| self | 873 | 0 | 23 | 100.0% |
| inherited | 83 | 0 | 2 | 100.0% |
| typed | 7956 | 179 | 200 | 97.8% |
| name | 205 | 55 | 562 | 78.8% |

Overall precision where Jedi has an answer: 96.2% (13807/14352).
Recall: 93.8%. Of the calls Jedi resolves to a definition in the repository, the resolver finds the same one for 13807, a different one for 545, and none for 364.
