# Bear/panda label check (Qwen3.5-9B on box crops)

801 boxes, 773 s. Rows: Open Images label, columns: VLM answer.

| OI \ VLM | panda | bear | red panda | other animal | not real | unclear | unparsed |
|---|---|---|---|---|---|---|---|
| bear | 0 | 367 | 16 | 22 | 12 | 0 | 0 |
| panda | 340 | 0 | 9 | 4 | 29 | 2 | 0 |

Disagreements: 94 (11.7%), by first set: dev 11, ft_real_n50_s0 8, ft_real_n50_s1 3, ft_real_n50_s2 11, test 61
