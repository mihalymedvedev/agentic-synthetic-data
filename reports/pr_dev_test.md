# Precision, recall and false alarms on D_dev and D_test

Detections at confidence >= 0.25, matched to ground truth at IoU >= 0.5. P, R and F1 in %. FP/1k neg: false alarms per 1000 images without the class. D_dev: 600 images; D_dev_neg5000: 5600; D_test: 5000.

## D_dev

| model | FH P / R | SS P / R | PM P / R | mean P / R / F1 | FH FP/1k neg | SS FP/1k neg | PM FP/1k neg |
|---|---|---|---|---|---|---|---|
| baseline | 63 / 44 | 67 / 57 | 45 / 30 | 59 / 44 / 50 | 41 | 43 | 108 |
| static_32 | 64 / 50 | 68 / 59 | 42 / 30 | 58 / 46 / 51 | 51 | 53 | 138 |
| static_48 | 71 / 54 | 77 / 57 | 56 / 27 | 68 / 46 / 55 | 35 | 33 | 69 |
| static_57 | 70 / 53 | 69 / 59 | 50 / 29 | 63 / 47 / 54 | 41 | 51 | 91 |
| all_136 | 63 / 56 | 71 / 59 | 47 / 28 | 60 / 48 / 53 | 57 | 39 | 103 |
| mode_free | 80 / 53 | 67 / 60 | 47 / 30 | 65 / 48 / 55 | 20 | 51 | 87 |
| mode_layout | 66 / 52 | 73 / 60 | 42 / 26 | 60 / 46 / 52 | 47 | 37 | 93 |
| mode_insert | 66 / 55 | 70 / 63 | 48 / 24 | 61 / 47 / 53 | 41 | 49 | 81 |
| qwen_1 | 68 / 45 | 69 / 57 | 46 / 25 | 61 / 42 / 50 | 39 | 39 | 91 |
| qwen_2 | 66 / 50 | 71 / 57 | 45 / 26 | 61 / 44 / 51 | 41 | 30 | 95 |
| claude_round1 | 64 / 47 | 64 / 62 | 39 / 29 | 56 / 46 / 50 | 55 | 49 | 138 |
| claude_round2 | 69 / 49 | 68 / 58 | 48 / 26 | 62 / 44 / 51 | 37 | 45 | 91 |
| claude_final | 71 / 51 | 64 / 58 | 41 / 27 | 59 / 45 / 51 | 41 | 49 | 114 |

Recall by size (dev), found / total:

| model | FH small | FH medium | FH large | SS small | SS medium | SS large | PM small | PM medium | PM large |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 1/26 | 12/29 | 39/64 | 8/34 | 18/39 | 57/72 | 3/105 | 12/44 | 49/66 |
| static_32 | 1/26 | 13/29 | 45/64 | 8/34 | 20/39 | 58/72 | 1/105 | 16/44 | 47/66 |
| static_48 | 0/26 | 16/29 | 48/64 | 8/34 | 17/39 | 58/72 | 0/105 | 13/44 | 46/66 |
| static_57 | 1/26 | 15/29 | 47/64 | 10/34 | 18/39 | 58/72 | 1/105 | 14/44 | 48/66 |
| all_136 | 1/26 | 17/29 | 49/64 | 10/34 | 18/39 | 58/72 | 0/105 | 12/44 | 48/66 |
| mode_free | 1/26 | 15/29 | 47/64 | 9/34 | 21/39 | 57/72 | 3/105 | 15/44 | 47/66 |
| mode_layout | 1/26 | 16/29 | 45/64 | 10/34 | 22/39 | 55/72 | 0/105 | 9/44 | 46/66 |
| mode_insert | 2/26 | 16/29 | 48/64 | 10/34 | 22/39 | 59/72 | 0/105 | 7/44 | 44/66 |
| qwen_1 | 2/26 | 12/29 | 40/64 | 6/34 | 18/39 | 58/72 | 2/105 | 8/44 | 43/66 |
| qwen_2 | 7/26 | 12/29 | 40/64 | 11/34 | 16/39 | 55/72 | 0/105 | 10/44 | 45/66 |
| claude_round1 | 4/26 | 14/29 | 38/64 | 12/34 | 22/39 | 56/72 | 2/105 | 15/44 | 46/66 |
| claude_round2 | 2/26 | 15/29 | 41/64 | 12/34 | 18/39 | 54/72 | 1/105 | 11/44 | 44/66 |
| claude_final | 4/26 | 16/29 | 41/64 | 12/34 | 17/39 | 55/72 | 1/105 | 14/44 | 42/66 |

False alarms by what they cover (dev):

| model | class | TP | FP | same class | another target | another COCO object | nothing labelled | most common objects under them |
|---|---|---|---|---|---|---|---|---|
| baseline | FH | 52 | 30 | 4 | 6 | 11 | 9 | person 4, motorcycle 1, vase 1 |
| baseline | SS | 83 | 41 | 5 | 1 | 7 | 28 | kite 3, traffic light 2, tennis racket 2 |
| baseline | PM | 64 | 77 | 15 | 17 | 12 | 33 | car 2, bus 2, toilet 2 |
| static_32 | FH | 59 | 33 | 3 | 2 | 20 | 8 | person 6, vase 2, car 2 |
| static_32 | SS | 86 | 40 | 3 | 1 | 6 | 30 | kite 1, tennis racket 1, book 1 |
| static_32 | PM | 64 | 88 | 11 | 17 | 24 | 36 | bus 6, car 2, truck 2 |
| static_48 | FH | 64 | 26 | 2 | 2 | 13 | 9 | vase 3, wine glass 3, person 2 |
| static_48 | SS | 83 | 25 | 2 | 1 | 4 | 18 | scissors 1, clock 1, kite 1 |
| static_48 | PM | 59 | 46 | 8 | 9 | 8 | 21 | bus 2, chair 1, toilet 1 |
| static_57 | FH | 63 | 27 | 1 | 2 | 15 | 9 | person 5, vase 2, kite 2 |
| static_57 | SS | 86 | 38 | 3 | 4 | 5 | 26 | clock 1, kite 1, donut 1 |
| static_57 | PM | 63 | 64 | 11 | 8 | 15 | 30 | bus 4, car 3, chair 3 |
| all_136 | FH | 67 | 39 | 3 | 1 | 14 | 21 | wine glass 3, person 2, vase 2 |
| all_136 | SS | 86 | 35 | 2 | 1 | 3 | 29 | scissors 1, kite 1, tennis racket 1 |
| all_136 | PM | 60 | 68 | 10 | 10 | 11 | 37 | car 2, truck 2, traffic light 2 |
| mode_free | FH | 63 | 16 | 1 | 3 | 5 | 7 | vase 2, person 1, dog 1 |
| mode_free | SS | 87 | 43 | 5 | 0 | 7 | 31 | traffic light 2, kite 1, dog 1 |
| mode_free | PM | 65 | 72 | 14 | 7 | 19 | 32 | bus 4, traffic light 3, chair 2 |
| mode_layout | FH | 62 | 32 | 1 | 3 | 19 | 9 | person 5, wine glass 3, vase 2 |
| mode_layout | SS | 87 | 32 | 2 | 0 | 5 | 25 | kite 1, tennis racket 1, frisbee 1 |
| mode_layout | PM | 55 | 75 | 13 | 12 | 15 | 35 | car 4, bus 3, truck 1 |
| mode_insert | FH | 66 | 34 | 6 | 7 | 13 | 8 | person 5, bottle 2, kite 2 |
| mode_insert | SS | 91 | 39 | 3 | 2 | 3 | 31 | kite 1, frisbee 1, tennis racket 1 |
| mode_insert | PM | 51 | 56 | 11 | 12 | 12 | 21 | truck 2, traffic light 2, chair 1 |
| qwen_1 | FH | 54 | 25 | 1 | 2 | 15 | 7 | person 6, dog 2, kite 2 |
| qwen_1 | SS | 82 | 37 | 4 | 0 | 2 | 31 | dog 1, frisbee 1 |
| qwen_1 | PM | 53 | 63 | 8 | 15 | 12 | 28 | truck 3, bus 2, car 2 |
| qwen_2 | FH | 59 | 30 | 2 | 5 | 11 | 12 | person 5, vase 1, motorcycle 1 |
| qwen_2 | SS | 82 | 34 | 6 | 1 | 2 | 25 | kite 1, tennis racket 1 |
| qwen_2 | PM | 55 | 67 | 9 | 10 | 13 | 35 | bus 4, truck 2, oven 2 |
| claude_round1 | FH | 56 | 32 | 2 | 7 | 13 | 10 | person 6, vase 2, bicycle 1 |
| claude_round1 | SS | 90 | 51 | 4 | 0 | 6 | 41 | traffic light 2, kite 1, person 1 |
| claude_round1 | PM | 63 | 97 | 16 | 20 | 12 | 49 | bus 4, chair 2, toilet 1 |
| claude_round2 | FH | 58 | 26 | 5 | 0 | 14 | 7 | person 5, wine glass 3, motorcycle 1 |
| claude_round2 | SS | 84 | 40 | 2 | 0 | 6 | 32 | traffic light 2, kite 1, tennis racket 1 |
| claude_round2 | PM | 56 | 61 | 8 | 15 | 11 | 27 | bus 4, bottle 2, chair 1 |
| claude_final | FH | 61 | 25 | 3 | 3 | 10 | 9 | person 3, bicycle 1, dog 1 |
| claude_final | SS | 84 | 47 | 2 | 0 | 9 | 36 | traffic light 3, tennis racket 2, umbrella 1 |
| claude_final | PM | 57 | 83 | 14 | 22 | 13 | 34 | bus 4, person 1, clock 1 |

## D_dev_neg5000

| model | FH P / R | SS P / R | PM P / R | mean P / R / F1 | FH FP/1k neg | SS FP/1k neg | PM FP/1k neg |
|---|---|---|---|---|---|---|---|
| baseline | 22 / 44 | 33 / 57 | 14 / 30 | 23 / 44 / 30 | 31 | 27 | 70 |
| static_32 | 26 / 50 | 30 / 59 | 12 / 30 | 23 / 46 / 30 | 29 | 34 | 86 |
| static_48 | 29 / 54 | 33 / 57 | 15 / 27 | 26 / 46 / 33 | 26 | 29 | 58 |
| static_57 | 30 / 53 | 29 / 59 | 13 / 29 | 24 / 47 / 32 | 25 | 35 | 73 |
| all_136 | 21 / 56 | 30 / 59 | 12 / 28 | 21 / 48 / 29 | 43 | 34 | 78 |
| mode_free | 30 / 53 | 27 / 60 | 13 / 30 | 23 / 48 / 31 | 26 | 39 | 71 |
| mode_layout | 23 / 52 | 31 / 60 | 12 / 26 | 22 / 46 / 30 | 35 | 33 | 71 |
| mode_insert | 22 / 55 | 32 / 63 | 13 / 24 | 22 / 47 / 30 | 40 | 32 | 60 |
| qwen_1 | 24 / 45 | 32 / 57 | 12 / 25 | 23 / 42 / 30 | 30 | 28 | 64 |
| qwen_2 | 23 / 50 | 31 / 57 | 12 / 26 | 22 / 44 / 29 | 34 | 29 | 67 |
| claude_round1 | 19 / 47 | 29 / 62 | 12 / 29 | 20 / 46 / 28 | 42 | 35 | 80 |
| claude_round2 | 26 / 49 | 32 / 58 | 15 / 26 | 24 / 44 / 32 | 28 | 29 | 56 |
| claude_final | 27 / 51 | 28 / 58 | 13 / 27 | 22 / 45 / 30 | 30 | 35 | 66 |

Recall by size (dev_neg5000), found / total:

| model | FH small | FH medium | FH large | SS small | SS medium | SS large | PM small | PM medium | PM large |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 1/26 | 12/29 | 39/64 | 8/34 | 18/39 | 57/72 | 3/105 | 12/44 | 49/66 |
| static_32 | 1/26 | 13/29 | 45/64 | 8/34 | 20/39 | 58/72 | 1/105 | 16/44 | 47/66 |
| static_48 | 0/26 | 16/29 | 48/64 | 8/34 | 17/39 | 58/72 | 0/105 | 13/44 | 46/66 |
| static_57 | 1/26 | 15/29 | 47/64 | 10/34 | 18/39 | 58/72 | 1/105 | 14/44 | 48/66 |
| all_136 | 1/26 | 17/29 | 49/64 | 10/34 | 18/39 | 58/72 | 0/105 | 12/44 | 48/66 |
| mode_free | 1/26 | 15/29 | 47/64 | 9/34 | 21/39 | 57/72 | 3/105 | 15/44 | 47/66 |
| mode_layout | 1/26 | 16/29 | 45/64 | 10/34 | 22/39 | 55/72 | 0/105 | 9/44 | 46/66 |
| mode_insert | 2/26 | 16/29 | 48/64 | 10/34 | 22/39 | 59/72 | 0/105 | 7/44 | 44/66 |
| qwen_1 | 2/26 | 12/29 | 40/64 | 6/34 | 18/39 | 58/72 | 2/105 | 8/44 | 43/66 |
| qwen_2 | 7/26 | 12/29 | 40/64 | 11/34 | 16/39 | 55/72 | 0/105 | 10/44 | 45/66 |
| claude_round1 | 4/26 | 14/29 | 38/64 | 12/34 | 22/39 | 56/72 | 2/105 | 15/44 | 46/66 |
| claude_round2 | 2/26 | 15/29 | 41/64 | 12/34 | 18/39 | 54/72 | 1/105 | 11/44 | 44/66 |
| claude_final | 4/26 | 16/29 | 41/64 | 12/34 | 17/39 | 55/72 | 1/105 | 14/44 | 42/66 |

False alarms by what they cover (dev_neg5000):

| model | class | TP | FP | same class | another target | another COCO object | nothing labelled | most common objects under them |
|---|---|---|---|---|---|---|---|---|
| baseline | FH | 52 | 181 | 4 | 6 | 87 | 84 | person 21, motorcycle 10, bottle 9 |
| baseline | SS | 83 | 170 | 5 | 1 | 37 | 127 | kite 15, traffic light 5, umbrella 3 |
| baseline | PM | 64 | 408 | 15 | 17 | 199 | 177 | bottle 31, bus 24, cup 15 |
| static_32 | FH | 59 | 168 | 3 | 2 | 90 | 73 | person 19, vase 10, bottle 9 |
| static_32 | SS | 86 | 200 | 3 | 1 | 36 | 160 | kite 11, tennis racket 3, frisbee 3 |
| static_32 | PM | 64 | 491 | 11 | 17 | 250 | 213 | bus 29, bottle 25, chair 21 |
| static_48 | FH | 64 | 154 | 2 | 2 | 81 | 69 | person 18, bottle 13, vase 12 |
| static_48 | SS | 83 | 170 | 2 | 1 | 19 | 148 | kite 7, scissors 2, frisbee 2 |
| static_48 | PM | 59 | 328 | 8 | 9 | 159 | 152 | bottle 20, cup 16, bus 11 |
| static_57 | FH | 63 | 145 | 1 | 2 | 85 | 57 | person 23, cup 10, vase 8 |
| static_57 | SS | 86 | 206 | 3 | 4 | 37 | 162 | kite 13, clock 3, umbrella 3 |
| static_57 | PM | 63 | 421 | 11 | 8 | 218 | 184 | bus 27, bottle 26, chair 14 |
| all_136 | FH | 67 | 247 | 3 | 1 | 128 | 115 | person 31, bottle 14, vase 12 |
| all_136 | SS | 86 | 204 | 2 | 1 | 40 | 161 | kite 19, tennis racket 5, scissors 2 |
| all_136 | PM | 60 | 448 | 10 | 10 | 213 | 215 | bottle 28, vase 17, person 16 |
| mode_free | FH | 63 | 149 | 1 | 3 | 63 | 82 | person 15, vase 7, bottle 5 |
| mode_free | SS | 87 | 232 | 5 | 0 | 51 | 176 | kite 16, traffic light 7, clock 6 |
| mode_free | PM | 65 | 420 | 14 | 7 | 214 | 185 | bus 30, bottle 18, traffic light 18 |
| mode_layout | FH | 62 | 203 | 1 | 3 | 109 | 90 | person 28, cup 13, bottle 12 |
| mode_layout | SS | 87 | 196 | 2 | 0 | 48 | 146 | kite 16, frisbee 5, clock 5 |
| mode_layout | PM | 55 | 418 | 13 | 12 | 197 | 196 | bus 30, bottle 17, traffic light 13 |
| mode_insert | FH | 66 | 233 | 6 | 7 | 134 | 86 | person 30, bottle 13, vase 12 |
| mode_insert | SS | 91 | 189 | 3 | 2 | 35 | 149 | kite 8, frisbee 6, clock 3 |
| mode_insert | PM | 51 | 347 | 11 | 12 | 162 | 162 | bottle 21, cup 13, chair 12 |
| qwen_1 | FH | 54 | 172 | 1 | 2 | 106 | 63 | person 35, vase 9, dog 6 |
| qwen_1 | SS | 82 | 173 | 4 | 0 | 34 | 135 | kite 6, traffic light 4, umbrella 4 |
| qwen_1 | PM | 53 | 372 | 8 | 15 | 182 | 167 | person 22, bus 20, car 17 |
| qwen_2 | FH | 59 | 198 | 2 | 5 | 85 | 106 | person 25, motorcycle 8, cup 8 |
| qwen_2 | SS | 82 | 180 | 6 | 1 | 41 | 132 | kite 18, clock 6, frisbee 4 |
| qwen_2 | PM | 55 | 389 | 9 | 10 | 193 | 177 | bottle 29, bus 22, traffic light 13 |
| claude_round1 | FH | 56 | 233 | 2 | 7 | 120 | 104 | person 35, bottle 14, vase 11 |
| claude_round1 | SS | 90 | 217 | 4 | 0 | 44 | 169 | kite 8, clock 8, traffic light 5 |
| claude_round1 | PM | 63 | 466 | 16 | 20 | 213 | 217 | bus 24, bottle 20, traffic light 16 |
| claude_round2 | FH | 58 | 162 | 5 | 0 | 89 | 68 | person 29, cup 9, motorcycle 6 |
| claude_round2 | SS | 84 | 176 | 2 | 0 | 25 | 149 | traffic light 4, umbrella 4, person 3 |
| claude_round2 | PM | 56 | 322 | 8 | 15 | 154 | 145 | bottle 19, cup 17, bus 14 |
| claude_final | FH | 61 | 169 | 3 | 3 | 92 | 71 | person 33, bottle 8, cup 8 |
| claude_final | SS | 84 | 217 | 2 | 0 | 54 | 161 | umbrella 12, kite 10, tennis racket 4 |
| claude_final | PM | 57 | 390 | 14 | 22 | 189 | 165 | cup 19, bus 18, traffic light 16 |

## D_test

| model | FH P / R | SS P / R | PM P / R | mean P / R / F1 | FH FP/1k neg | SS FP/1k neg | PM FP/1k neg |
|---|---|---|---|---|---|---|---|
| baseline | 22 / 47 | 24 / 59 | 8 / 52 | 18 / 52 / 26 | 33 | 27 | 73 |
| static_32 | 25 / 54 | 18 / 57 | 7 / 50 | 17 / 54 / 25 | 32 | 39 | 82 |
| static_48 | 30 / 61 | 20 / 59 | 9 / 48 | 20 / 56 / 28 | 28 | 32 | 60 |
| static_57 | 26 / 59 | 19 / 63 | 8 / 48 | 18 / 57 / 27 | 34 | 38 | 65 |
| all_136 | 21 / 56 | 20 / 60 | 7 / 47 | 16 / 54 / 24 | 43 | 36 | 73 |
| mode_free | 24 / 52 | 17 / 56 | 7 / 45 | 16 / 51 / 23 | 32 | 40 | 76 |
| mode_layout | 23 / 54 | 21 / 59 | 6 / 43 | 17 / 52 / 25 | 36 | 32 | 76 |
| mode_insert | 22 / 53 | 19 / 59 | 8 / 42 | 16 / 51 / 24 | 38 | 35 | 58 |
| qwen_1 | 21 / 50 | 21 / 53 | 6 / 37 | 16 / 47 / 23 | 37 | 28 | 67 |
| qwen_2 | 21 / 52 | 22 / 59 | 8 / 47 | 17 / 53 / 25 | 39 | 31 | 65 |
| claude_round1 | 19 / 51 | 19 / 60 | 6 / 50 | 15 / 54 / 23 | 43 | 36 | 87 |
| claude_round2 | 25 / 53 | 24 / 59 | 9 / 47 | 20 / 53 / 28 | 31 | 27 | 56 |
| claude_final | 24 / 52 | 20 / 59 | 8 / 48 | 17 / 53 / 25 | 34 | 35 | 66 |

Recall by size (test), found / total:

| model | FH small | FH medium | FH large | SS small | SS medium | SS large | PM small | PM medium | PM large |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 3/23 | 10/23 | 34/55 | 2/25 | 15/20 | 27/30 | 0/14 | 7/19 | 24/27 |
| static_32 | 2/23 | 13/23 | 40/55 | 2/25 | 13/20 | 28/30 | 1/14 | 5/19 | 24/27 |
| static_48 | 3/23 | 16/23 | 43/55 | 2/25 | 14/20 | 28/30 | 0/14 | 6/19 | 23/27 |
| static_57 | 3/23 | 15/23 | 42/55 | 2/25 | 16/20 | 29/30 | 0/14 | 6/19 | 23/27 |
| all_136 | 1/23 | 16/23 | 40/55 | 2/25 | 15/20 | 28/30 | 0/14 | 6/19 | 22/27 |
| mode_free | 2/23 | 13/23 | 38/55 | 2/25 | 14/20 | 26/30 | 1/14 | 6/19 | 20/27 |
| mode_layout | 3/23 | 15/23 | 37/55 | 2/25 | 15/20 | 27/30 | 1/14 | 3/19 | 22/27 |
| mode_insert | 2/23 | 14/23 | 38/55 | 2/25 | 14/20 | 28/30 | 0/14 | 2/19 | 23/27 |
| qwen_1 | 2/23 | 13/23 | 35/55 | 3/25 | 12/20 | 25/30 | 0/14 | 4/19 | 18/27 |
| qwen_2 | 6/23 | 14/23 | 33/55 | 2/25 | 14/20 | 28/30 | 1/14 | 4/19 | 23/27 |
| claude_round1 | 3/23 | 16/23 | 33/55 | 2/25 | 15/20 | 28/30 | 0/14 | 8/19 | 22/27 |
| claude_round2 | 2/23 | 16/23 | 36/55 | 3/25 | 14/20 | 27/30 | 1/14 | 7/19 | 20/27 |
| claude_final | 4/23 | 16/23 | 33/55 | 3/25 | 15/20 | 26/30 | 0/14 | 8/19 | 21/27 |

False alarms by what they cover (test):

| model | class | TP | FP | same class | another target | another COCO object | nothing labelled | most common objects under them |
|---|---|---|---|---|---|---|---|---|
| baseline | FH | 47 | 169 | 0 | 2 | 89 | 78 | person 31, bottle 9, cup 8 |
| baseline | SS | 44 | 140 | 0 | 0 | 36 | 104 | kite 16, umbrella 6, frisbee 5 |
| baseline | PM | 31 | 371 | 2 | 4 | 180 | 185 | bus 21, bottle 16, suitcase 14 |
| static_32 | FH | 55 | 162 | 2 | 2 | 74 | 84 | person 20, bottle 11, vase 10 |
| static_32 | SS | 43 | 199 | 0 | 1 | 44 | 154 | kite 12, tennis racket 6, frisbee 5 |
| static_32 | PM | 30 | 415 | 2 | 7 | 204 | 202 | suitcase 20, bottle 20, bus 16 |
| static_48 | FH | 62 | 145 | 1 | 3 | 69 | 72 | person 22, bottle 12, vase 7 |
| static_48 | SS | 44 | 171 | 1 | 1 | 38 | 131 | kite 14, umbrella 6, frisbee 4 |
| static_48 | PM | 29 | 307 | 2 | 3 | 158 | 144 | bottle 20, cup 14, toilet 12 |
| static_57 | FH | 60 | 168 | 2 | 0 | 93 | 73 | person 28, bottle 11, vase 7 |
| static_57 | SS | 47 | 195 | 0 | 2 | 44 | 149 | kite 14, umbrella 6, clock 4 |
| static_57 | PM | 29 | 332 | 2 | 2 | 166 | 162 | bus 19, suitcase 17, bottle 15 |
| all_136 | FH | 57 | 219 | 2 | 2 | 100 | 115 | person 29, bottle 16, vase 6 |
| all_136 | SS | 45 | 185 | 2 | 1 | 42 | 140 | kite 17, tennis racket 6, clock 5 |
| all_136 | PM | 28 | 368 | 2 | 2 | 170 | 194 | bottle 22, person 17, cell phone 11 |
| mode_free | FH | 53 | 164 | 1 | 2 | 81 | 80 | person 31, bottle 7, vase 6 |
| mode_free | SS | 42 | 211 | 0 | 2 | 49 | 160 | kite 15, umbrella 7, tennis racket 6 |
| mode_free | PM | 27 | 384 | 2 | 4 | 175 | 203 | bus 15, car 14, suitcase 14 |
| mode_layout | FH | 55 | 182 | 1 | 3 | 83 | 95 | person 25, vase 12, cup 9 |
| mode_layout | SS | 44 | 167 | 1 | 1 | 34 | 131 | kite 10, frisbee 4, clock 3 |
| mode_layout | PM | 26 | 387 | 2 | 9 | 169 | 207 | suitcase 22, toilet 12, train 12 |
| mode_insert | FH | 54 | 197 | 1 | 3 | 108 | 85 | person 31, vase 13, bottle 11 |
| mode_insert | SS | 44 | 186 | 0 | 2 | 47 | 137 | kite 12, frisbee 5, umbrella 5 |
| mode_insert | PM | 25 | 291 | 0 | 4 | 132 | 155 | bottle 16, suitcase 13, cell phone 10 |
| qwen_1 | FH | 50 | 185 | 0 | 2 | 100 | 83 | person 34, bottle 12, vase 7 |
| qwen_1 | SS | 40 | 149 | 0 | 0 | 30 | 119 | kite 9, umbrella 6, clock 4 |
| qwen_1 | PM | 22 | 340 | 3 | 7 | 148 | 182 | suitcase 18, person 16, car 14 |
| qwen_2 | FH | 53 | 196 | 1 | 3 | 85 | 107 | person 36, bottle 7, vase 5 |
| qwen_2 | SS | 44 | 159 | 0 | 1 | 40 | 118 | kite 13, frisbee 5, tennis racket 4 |
| qwen_2 | PM | 28 | 328 | 0 | 4 | 161 | 163 | bottle 20, suitcase 19, bus 14 |
| claude_round1 | FH | 52 | 215 | 2 | 0 | 105 | 108 | person 41, bottle 12, cup 10 |
| claude_round1 | SS | 45 | 187 | 1 | 1 | 47 | 138 | kite 13, clock 9, frisbee 4 |
| claude_round1 | PM | 30 | 441 | 1 | 4 | 198 | 238 | bottle 19, suitcase 16, cell phone 13 |
| claude_round2 | FH | 54 | 158 | 0 | 0 | 75 | 83 | person 15, bottle 15, vase 8 |
| claude_round2 | SS | 44 | 138 | 1 | 0 | 30 | 107 | umbrella 5, kite 5, frisbee 4 |
| claude_round2 | PM | 28 | 281 | 2 | 4 | 130 | 145 | bottle 14, suitcase 13, cup 10 |
| claude_final | FH | 53 | 167 | 0 | 0 | 94 | 73 | person 34, vase 10, cup 8 |
| claude_final | SS | 44 | 181 | 2 | 1 | 54 | 124 | kite 16, umbrella 10, tennis racket 5 |
| claude_final | PM | 29 | 337 | 2 | 6 | 160 | 169 | suitcase 15, cup 14, toilet 11 |

