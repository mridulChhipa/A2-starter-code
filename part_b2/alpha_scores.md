# Part B2 alpha sweep

Alpha is constant for the whole training run. GIFs were disabled.
Settings: T = 240 s, discount = 0.99, 10 evaluation episodes per score.
Code: part_b2/agent.py

| Alpha | Run | Score |
| ----- | --- | ----- |
| 0.10 | 1 | 6.3580 |
| 0.10 | 2 | 6.4150 |
| 0.15 | 1 | 7.0038 |
| 0.15 | 2 | 7.1565 |
| 0.20 | 1 | 5.4488 |
| 0.20 | 2 | 5.6998 |
| 0.25 | 1 | 6.6325 |
| 0.25 | 2 | 6.9741 |
| 0.30 | 1 | 6.7964 |
| 0.30 | 2 | 6.2824 |

| Alpha | Mean |
| ----- | ---- |
| 0.10 | 6.3865 |
| 0.15 | 7.0802 |
| 0.20 | 5.5743 |
| 0.25 | 6.8033 |
| 0.30 | 6.5394 |
