| model, GPUs | shard / rank | step (A) | failures / day | variant | lost per failure, GPU-h | network per step per rank (% of 400 Gbps over the step) | host RAM per rank (% of 250 GB) | restore | $ lost per day |
|---|---|---|---|---|---|---|---|---|---|
| 7B, 1k | 6.8 M | 0.41 s | 0.48 | (a) Gemini in-memory, every step | 171 | 82 MB (0.40%) | 0.16 GB (0.1%) | ~3 s + restart | $570 |
| 7B, 1k | 6.8 M | 0.41 s | 0.48 | (s) storage every 100 steps | 176 | 1 MB (0.00%) | 82 MB (0.0%) | load + restart | $589 |
| 7B, 1k | 6.8 M | 0.41 s | 0.48 | (b1) ours, rolling replica | 171 | 8 MB (0.04%) (writer CPU 0.11 s/step = 28% of the step, receiver replay 0.01 s) | 0.16 GB (0.1%) | ~3 s + restart | $570 |
| 7B, 1k | 6.8 M | 0.41 s | 0.48 | (b2) ours, base + log | 171 | 9 MB (0.04%) (writer CPU 0.11 s/step = 28% of the step) | 1.73 GB (0.7%) | 4 s + restart | $570 |
| 7B, 16k | 0.4 M | 0.10 s | 7.76 | (a) Gemini in-memory, every step | 2731 | 5 MB (0.10%) | 10 MB (0.0%) | ~3 s + restart | $145,786 |
| 7B, 16k | 0.4 M | 0.10 s | 7.76 | (s) storage every 100 steps | 2754 | 0 MB (0.00%) | 5 MB (0.0%) | load + restart | $147,019 |
| 7B, 16k | 0.4 M | 0.10 s | 7.76 | (b1) ours, rolling replica | 2731 | 0 MB (0.01%) (writer CPU 0.01 s/step = 7% of the step, receiver replay 0.00 s) | 10 MB (0.0%) | ~3 s + restart | $145,786 |
| 7B, 16k | 0.4 M | 0.10 s | 7.76 | (b2) ours, base + log | 2731 | 1 MB (0.01%) (writer CPU 0.01 s/step = 7% of the step) | 0.11 GB (0.0%) | 3 s + restart | $145,797 |
| 70B, 1k | 68.4 M | 4.10 s | 0.48 | (a) Gemini in-memory, every step | 171 | 0.82 GB (0.40%) | 1.64 GB (0.7%) | ~3 s + restart | $571 |
| 70B, 1k | 68.4 M | 4.10 s | 0.48 | (s) storage every 100 steps | 229 | 8 MB (0.00%) | 0.82 GB (0.3%) | load + restart | $764 |
| 70B, 1k | 68.4 M | 4.10 s | 0.48 | (b1) ours, rolling replica | 171 | 78 MB (0.04%) (writer CPU 1.14 s/step = 28% of the step, receiver replay 0.15 s) | 1.64 GB (0.7%) | ~3 s + restart | $571 |
| 70B, 1k | 68.4 M | 4.10 s | 0.48 | (b2) ours, base + log | 173 | 86 MB (0.04%) (writer CPU 1.14 s/step = 28% of the step) | 17.25 GB (6.9%) | 10 s + restart | $578 |
| 70B, 16k | 4.3 M | 1.03 s | 7.76 | (a) Gemini in-memory, every step | 2733 | 51 MB (0.10%) | 0.10 GB (0.0%) | ~3 s + restart | $145,898 |
| 70B, 16k | 4.3 M | 1.03 s | 7.76 | (s) storage every 100 steps | 2964 | 1 MB (0.00%) | 51 MB (0.0%) | load + restart | $158,229 |
| 70B, 16k | 4.3 M | 1.03 s | 7.76 | (b1) ours, rolling replica | 2733 | 5 MB (0.01%) (writer CPU 0.07 s/step = 7% of the step, receiver replay 0.01 s) | 0.10 GB (0.0%) | ~3 s + restart | $145,898 |
| 70B, 16k | 4.3 M | 1.03 s | 7.76 | (b2) ours, base + log | 2735 | 5 MB (0.01%) (writer CPU 0.07 s/step = 7% of the step) | 1.08 GB (0.4%) | 3 s + restart | $146,010 |

7B on 1k GPUs: run costs $169,083/day; restarts alone $569/day (0.3%); storage-every-100 minus Gemini = $19/day (0.01% of the run); b1 minus Gemini = $0, b2 minus Gemini = $1/day
7B on 16k GPUs: run costs $2,705,326/day; restarts alone $145,773/day (5.4%); storage-every-100 minus Gemini = $1,233/day (0.05% of the run); b1 minus Gemini = $0, b2 minus Gemini = $11/day
70B on 1k GPUs: run costs $169,083/day; restarts alone $569/day (0.3%); storage-every-100 minus Gemini = $193/day (0.11% of the run); b1 minus Gemini = $0, b2 minus Gemini = $7/day
70B on 16k GPUs: run costs $2,705,326/day; restarts alone $145,773/day (5.4%); storage-every-100 minus Gemini = $12,332/day (0.46% of the run); b1 minus Gemini = $0, b2 minus Gemini = $113/day
