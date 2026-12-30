# Pushing a shelf with a finished fold on it in under the table top: 9 of 24 folds stay, 2026-12-30, RTX 3090

`run_shelf.sh` at a71e0fd (6ef97aa plus a fix so that it runs on Python 3.11). The last cloth frame of eight folds that
passed LeHome's rule, all from one-piece garments and folded at ordinary friction. Three frictions each, 24 cases, no
crashes. A fold stays when 95% of the cloth on the table moves less than 1 cm and nothing slides off.

The table says how far the cloth on the table moved: median / 95th percentile, in cm. Bold: stays.

| Design | Fold | 0.25, 0.61, 0.3 | 0.5, 0.4, 0.3 | 0.5, 0.4, 0.4 |
| --- | --- | --- | --- | --- |
| tall_onepost | Long top Seen_5 (not neat) | **0.0 / 0.4** | **0.0 / 0.5** | **0.1 / 0.4** |
| tall_onepost | Long top Seen_8 | 0.2 / 2.0 | 4.3 / 11.8 | **0.2 / 0.4** |
| tall_onepost | Short trousers Seen_6 | 0.1 / 2.5 | 0.1 / 1.3 | 0.1 / 1.4 |
| tall_onepost | Long trousers Seen_0 | **0.1 / 0.4** | 0.3 / 1.2 | **0.0 / 0.3** |
| pitch_onepost | Long top Seen_6 | 17.7 / 21.6 | 9.2 / 10.9 | 1.3 / 1.7 |
| pitch_onepost | Long top Seen_8 | 0.3 / 1.4 | 15.2 / 21.4 | 1.5 / 4.0 |
| pitch_onepost | Short trousers Seen_6 | **0.0 / 0.5** | **0.1 / 0.7** | 0.1 / 1.4 |
| pitch_onepost | Long trousers Seen_0 | **0.0 / 0.4** | 0.5 / 1.4 | 0.1 / 1.1 |
| | Stay | 4 of 8 | 2 of 8 | 3 of 8 |

The frictions are guesses: cloth on cloth, on the table, on the shelf.

- Four cases slid badly, the middle of the cloth moving 4 to 18 cm. All are long tops: Seen_6 (pitch_onepost) at two
  frictions, and Seen_8 on both designs at 0.5, 0.4, 0.3.
- The other 11 failures are narrower: the middle of the cloth moved at most 1.5 cm, mostly under 0.5 cm, with only
  part of the fold moving more.
- The long trousers never moved more than 1.5 cm.
- The long top that wasn't neat stayed at every friction. Eight folds are too few to say which kinds stay.

Recordings used, in `fold_runs/` on hal: `sewn_seed0_top_long/tall_onepost/top_long_Seen_5_0`, and from
`refuse_others_seed0`: tall_onepost top_long_Seen_8_0, pant_short_Seen_6_0, pant_long_Seen_0_0; pitch_onepost
top_long_Seen_6_0, top_long_Seen_8_0, pant_short_Seen_6_0, pant_long_Seen_0_0. Rows in `shelf_bench.csv` are in this
order. The cloth recordings are on hal in `carry_runs/shelf_1230_0208`.
