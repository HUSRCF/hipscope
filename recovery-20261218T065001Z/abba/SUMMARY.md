| Metric | A1 | B1 | B2 | A2 | A median | B median | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| PP512 (tok/s) | 54.349 | 207.615 | 207.633 | 54.194 | 54.272 | 207.624 | 3.826x |
| PP1024 (tok/s) | 32.426 | 193.831 | 194.143 | 32.397 | 32.411 | 193.987 | 5.985x |
| PP2048 (tok/s) | 12.176 | 181.480 | 181.436 | 12.150 | 12.163 | 181.458 | 14.919x |
| Real prefill (tok/s) | 65.830 | 207.806 | 207.733 | 65.916 | 65.873 | 207.769 | 3.154x |
| Client TTFT (s) | 5.374 | 1.712 | 1.715 | 5.369 | 5.372 | 1.713 | 3.135x |
| Client decode (tok/s) | 1.296 | 47.804 | 48.279 | 1.294 | 1.295 | 48.041 | 37.099x |

Real prompt tokens: 353.
Output token counts: [64, 64, 64, 64].
Finish reasons: ['length', 'length', 'length', 'length'].
Streamed fragments and finish reason match across all four arms: True.
