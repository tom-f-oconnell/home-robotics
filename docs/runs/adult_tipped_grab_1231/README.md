# The tipped grab on whole clothes in a grown man's size: closed hard it goes through the cloth, closed gently it lets go, 2026-12-31, RTX 3090

`adult_fold.py` on tall_onepost with the cloth's faces kept out of the fingers, asset Seen_8, one start each. Every run was stopped
after fold 1, because the cloth ended over 10 cm off or had slipped out of a hand. So nothing was run on pitch_onepost.

| Garment | Commit | How it closes | Points near the fingers: closed, at drop (r; l) | Off before the hand left, then after, mm (r; l) |
| --- | --- | --- | --- | --- |
| Long trousers | 373b75e | to 3.5 mm | 206, 178; 230, 204 | 11, 237; 39, 250 |
| T-shirt, sleeve | 373b75e | to 3.5 mm | l 173, 100 | l 6, 120 |
| Long trousers | 373b75e | to 8 mm | 145, 0; 204, 0 | 298, 298; 292, 292 |
| Long trousers | 373b75e | to 12 mm | 135, 0; 149, 0 | 288, 289; 294, 294 |
| Long trousers | bd7d8fb | until the cloth pushes back with 2 N (0.45 lbf) | 130, 0; 203, 0 | 296, 296; 223, 224 |
| T-shirt, sleeve | bd7d8fb | until the cloth pushes back with 2 N (0.45 lbf) | l 69, 0 | l 25, 25 |

- `closed_hard.png`: the finger doesn't get under the edge, it pushes it into a wad 1 to 2 cm high. Closing to 3.5 mm presses the wad
  3 to 5 mm into both fingertips, although faces are kept out, and each fingertip then carries its share away.
- `closed_gently.png`: with 2 N (0.45 lbf) the fingers stop 7 to 16 mm apart, nothing goes into them, and the wad slips out while lifting.

## Which way of taking the trousers' edge: straight down with 5 N (1.1 lbf), clean in 3 of 4

`run_edge_sweep.sh` at bd7d8fb: a piece of the trousers as they lay after settling, two places on the edge, two frictions between
layers (0.5, 0.25), one run each. Clean: over half of the edge held, no cloth deep in the fingers, nothing comes up with the open hand.

| Hand | Push, N (1 N = 0.22 lbf) | In from the edge, mm | Held, y 0.276 (0.5 / 0.25) | Held, y -0.276 (0.5 / 0.25) | Clean |
| --- | --- | --- | --- | --- | --- |
| Straight down | 5 | 25 | 0.75 / 0.73 | 0.70 / 0.78 | **3 of 4** |
| Straight down | 5 | 15 | 0.93 / 0.95 | 1.0 / 0.87 | 1 of 4 |
| Straight down, pressing the cloth with 3 N (0.67 lbf) first | 5 | 25 | 0.72 / 0.68 | 0.68 / 0.75 | 1 of 4 |
| Straight down | 2 | 25 | 0.54 / 0.58 | 0 / 0 | 0 of 4 |
| Tipped 30 degrees | 2 | 25 | 1.0 / 1.0 | 0 / 0 | 1 of 4 |
| Tipped 30 degrees | 5 | 25 | 1.0 / 1.0 | 1.0 / 0.97 | 0 of 4 |

- Whether 2 N (0.45 lbf) holds depends on the place on the edge, not on the friction between layers.
- The three clean ones land the edge 2.7 to 4.3 cm short.
- Only the trousers' edge was tried, not a sleeve.

Files: `folds.csv`, `edge_sweep.jsonl`, the two pictures (sections through the right hand's fingertips on the trousers). The recordings are on hal in
`fold_runs/adult13_*`, `adult14_*` and `edge_sweep*`.
