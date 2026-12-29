# Loading dishes from what the head camera sees, 2026-12-29, RTX 3090

933ebc5, 12 seeds of 9 items for each design. "Exact" gives the robot the true positions; "camera" uses the
detector on the head camera's picture. No crashes.

| Design | Exact | Camera |
| --- | --- | --- |
| tall_stock_gripper | 103/108 | 100/108 |
| pitch | 97/108 | 91/108 |

- Teaspoons are the weak item: 7/12 in all four runs. On pitch, spoons are 8/12 with both.
- The camera costs 3 and 6 items, nearly all mugs, glasses and plates. Teaspoons and spoons are
  no worse with it.

| Finding items | Model shapes | tall_stock_gripper | pitch |
| --- | --- | --- | --- |
| Found | simple | 89/99 | 77/99 |
| Named right | simple | 88 | 73 |
| Seen but not there | simple | 1 | 11 |
| Median error | simple | 8.5 mm | 6.5 mm |
| Found | scanned | 83/85 | 81/85 |
| Named right | scanned | 77 | 67 |
| Seen but not there | scanned | 9 | 7 |
| Median error | scanned | 8.3 mm | 10.6 mm |

Speed while the graphics card was shared with other jobs (`speed.txt`): 0.225 s to find items in one tile,
0.257 s to outline ten. `cases.csv` has one line per item.

Alone on the card, `HOMEBOT_VISION_GPU_GB=3`, three runs each, within 0.005 s of each other:

| Code | Tile | Ten outlines | Peak memory |
| --- | --- | --- | --- |
| 933ebc5 | 0.107 s | 0.125 s | 4348 MiB |
| a82f43d, gives memory back after each use | 0.141 s | 0.183 s | 2698 to 2954 MiB |
