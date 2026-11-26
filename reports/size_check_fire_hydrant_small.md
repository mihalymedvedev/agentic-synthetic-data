# Size check: small fire hydrant

8 images per mode, size="small", seed 7. Sizes as the side of a square of the same area, in px of the 640 px image; COCO small is under 32.

| mode | run | kept | passed | requested side (median) | labelled side (median) | labels under 32 px | why dropped |
|---|---|---|---|---|---|---|---|
| free | `gen-20261112-233717-03b255` | 8/8 | 8/8 | - | 268 | 0/8 | - |
| layout | `gen-20261112-234053-61c617` | 0/8 | 0/8 | 20 | - | 0/0 | {'not at the requested box': 8} |
| insert | `gen-20261112-234453-43be30` | 1/8 | 0/8 | 23 | 35 | 0/1 | {'not at the requested box': 7} |

Judge failures by weakest check: {'p_place': 1}

Sheet: `reports/size_check_fire_hydrant_small.jpg` (blue: requested box, yellow: label; caption: kept / passed, judge score).
