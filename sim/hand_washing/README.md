# Keeping the robot's fingers clean

**Short answer: wash, don't sanitize everything.** A small station on the kitchen counter (soap tub with brushes, rinse tub, towel) washes
one hand in about 45 s and both in about 85 s. Washing once after each dirty block of chores, and before the first chore that
needs clean hands, comes to about 8 minutes on a day with eight chores, a quarter of it an assumed 30 s walk to the counter each time. Slip-on covers that the robot changes itself also work in
simulation. Keep them for the toilet and raw meat, or leave them out at first.

All of this is simulated on the cheaper robot (`tall_onepost`). Nothing has been made, and **germs, grease and splashes are not simulated**.

## Is it needed?

Yes for a few jobs, no for most. What the fingers touch, measured by running whole chores (`where_dirt_lands.py`):

| Chore | Touched | Farthest from the fingertips |
|---|---|---|
| Serve wet food (1 run) | can opener, spoon, dish, food | 40 mm |
| Litter box (layout 0, run completed) | lid, scoop, can, bag loops, never litter itself | 40 mm |
| Litter box (layout 2, chore stopped early) | the scoop's handle slid up between the fingers | 91 mm, and it touched the palm |

- So the first 55 mm of the fingers has to be washable. The palm, motor and rails are 87 mm up and should never get wet: the
  [servo's datasheet](https://core-electronics.com.au/attachments/uploads/sts3215-smart-servo-datasheet-translated.pdf) gives no water rating.
- The scoop result is a gap: a handle that reaches the palm dirties parts that neither washing nor covers reach. Use a shorter handle, or grip it lower.
- Printed fingers are harder to clean than smooth ones. In [one study](https://real.mtak.hu/247468/1/446-article-p135.pdf) hand washing took PETG cups down only
  1.3 to 1.5 log (roughly 95 to 97%), with layer gaps the main risk. So put smooth silicone over everything that gets washed, and fill the
  step on the finger's inner face 30 to 50 mm from the tip, which bristles can't reach.

## When to wash

The rules are in `homebot/data/hygiene.yaml`; `python -m homebot.hygiene <chores in order>` prints where the washes go. No chore calls it yet.

| After or before | What |
|---|---|
| Before putting away clean dishes, food, clean clothes | wash, if the hands did anything else since the last wash |
| After litter, trash, toilet, raw meat | wash. Add 30 s in sanitizer when food or dishes come next |
| After bleach, detergent or a food mess | wash in water and soap, no sanitizer |
| Between two dirty jobs (litter, then trash) | nothing |
| Floors, cat play | nothing, until a job that needs clean hands |

Example: dishes, wet food, loading, cat water, litter, trash, mopping, folding takes 4 washes, 7.7 minutes in all.
Doing litter and trash last saves a wash. Only the low right hand reaches the floor, so the left one can stay the clean hand for taps and handles.

**Never put bleach on fingers straight from the litter box or toilet.** Urine holds ammonia, and with bleach
[that makes toxic gas](https://doh.wa.gov/community-and-environment/contaminants/bleach-mixing-dangers); so does bleach with vinegar. The station's order
(soap, rinse, then sanitizer) avoids it. [Wash first, then sanitize, and air dry](https://extension.illinois.edu/food-safety/cleaning-and-sanitizing).
For utensils USDA suggests [1 tablespoon of unscented bleach per gallon](https://www.fsis.usda.gov/es/node/3297) for several minutes, longer than our 30 s. Commercial
kitchens in [Wisconsin's food code](https://docs.legis.wisconsin.gov/code/admin_code/atcp/055/75_/_1227?up=1) need 10 s in chlorine or 30 s in other sanitizers. Mix it
[fresh every day](https://www.cdc.gov/hygiene/about/cleaning-and-disinfecting-with-bleach.html).
Sanitizer doesn't help against *Toxoplasma* from cat litter: its eggs
[resist most disinfectants](https://capcvet.org/guidelines/toxoplasmosis/). Washing them off, and scooping daily, is what counts.

**Chemicals:** by our estimate about 1 ml of liquid clings to a hand and a tub holds 0.6 l, so each tub thins a spill some 600 times. Plain water is enough for a bleach or detergent
spill on the fingers. It doesn't help if the spill reaches the motors.

## The wash station

Tubs in a row: brushes in soapy water, clean water, sanitizer (optional), a towel holder. The hand points straight down and scrubs up and down 10 times, opening and closing.

| | Result |
|---|---|
| Exact positions, both hands, layouts 0 to 4 | every one passed (layout 0 with sanitizer) |
| By camera, layouts 1, 2 and 4 | 3 of 3. Station found to within about 2 mm (0.08 in) |
| Finger surface scrubbed / rinsed / dried, first 55 mm | 96% / 100% / 90 to 96% |
| Water line | 62 mm up; 25 mm of air below the palm |
| Time, one hand / both / both with sanitizer | 43 s / 84 to 91 s / 151 s, with the drive along the counter |

"Scrubbed" means bristles rubbed over that spot, not that it is clean. Brush drag (5 N (1.1 lbf) a finger) is a guess.
A person changes the water daily and launders the towel. Two tubs of water aren't a running tap: after litter, change them before dishes.

## Slip-on covers

A silicone-lined pocket for each finger with a springy tongue that holds it, and flanges that slide into a rack. The hand pushes down into both, slides out, and
afterwards slides back in and lifts. The green drip tray under the rack is also what the camera looks for.

| | Result |
|---|---|
| On, drive away and back, off, twice in a row, with the rack 0 to 3 mm (up to 0.12 in) from where the robot thinks | 30 of 30 |
| The same with the rack 4 mm (0.16 in) off | 5 of 6 |
| The same with the rack 6 mm (0.24 in) off | 3 of 6. When it fails, the covers mostly stay on the hand |
| By camera, no help | 9 of 9 layouts (3 of them new). It usually places the rack to within 1 to 4 mm |
| Time | on 25 to 43 s, off 17 s, with looking and driving |
| Pulling one off | holds 8 N (1.8 lbf), slides at 12 N (2.7 lbf) |
| Fingers with covers on | close to 6 to 9 mm apart, so nothing thinner can be held |

- Not tested: any chore with covers on. They add 51 mm wide flanges and a gap between the fingers, which may be in the way.
- Covers may sit up to 15 mm from their place after coming off. The limit was first 8 mm; it was widened because the next put-on works from there.
- The tongue presses on a plain box inside the finger, because it caught on the seams of the simulator's finger shape.
  A narrower box wedged the finger in 2 of 24 runs, so a real tongue should be no wider than the finger's flat side.
- They take about as long as a wash, and still need washing by a person. So the station comes first.
- Disposable covers were not simulated. A thin glove or bag has no shape to push into, and the robot has no easy way to peel it off.

## Parts

| Part | Price | |
|---|---|---|
| Three-brush bar glass washer with suction base | $29.49 | [Bar Maid GWM-300](https://www.webstaurantstore.com/bar-maid-gwm-300-manual-glass-washer-with-3-brushes/929BRUSH3.html), seen Nov 2026. 20 cm (8 in) tall, taller than our tubs: cut the brushes down or use a deeper tub. Reviewers say the suction sometimes lets go |
| Three 1 quart tubs, 4 in deep | $5.97 | [Choice 1/9 pan](https://www.webstaurantstore.com/choice-1-9-size-clear-polycarbonate-food-pan-4-deep/176FP194CL.html), $1.99 each, seen Dec 2026. Wider than the simulated tubs (108 against 77 mm), so the station gets longer |
| Towel, printed holder, non-slip mat | about $10 | estimate |
| **Station** | **about $45** | before shipping |
| Covers and rack: PETG, silicone, springs | about $15 | estimate, for one hand |

## Run it

    python sim/hand_washing/wash.py 0 1 2 [--sanitize]        # about 10 s a layout
    python sim/hand_washing/covers.py 0 1 2 [--off 4]
    HOMEBOT_EYES=1 python sim/hand_washing/covers.py 4        # by camera, about 2 min

Skills: `wash_hand`, `put_on_covers`, `take_off_covers` in `homebot/skills/candidates/clean_hands.py`. Shapes: `sim/household/wash_station.py`, `finger_covers.py`.
