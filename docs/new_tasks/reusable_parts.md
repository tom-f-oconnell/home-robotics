# Reusable parts: if you need X, use Y

For whoever develops a new task. Checked against the code on 2 January 2027. After a task, add what the next one could reuse.

**How far to trust a part** is how widely it's used and what is known to be wrong with it. All of it has only run in simulation, mostly on a few layouts.

## Moving

| If you need | Use | How far to trust it |
| --- | --- | --- |
| The robot itself, with its variants | [`robot/aharobot/variants.py`](../../robot/aharobot/variants.py) | Every chore. Sizes from the real design, the taller lift and the post are ours |
| To move joints, run the simulation, solve for a hand pose | `Controller` in [`aharobot_utils.py`](../../robot/aharobot/aharobot_utils.py) | Every chore. Goes straight there: it doesn't look for obstacles |
| To stand in the right place, drive there, grip and carry | [`grasping.py`](../../robot/aharobot/grasping.py) | Most chores. `close_gripper` presses thin rims with only 2.4 N (0.5 lbf). `drive_base` may slide sideways, which the real base can't |
| A way for the arm round obstacles | [`planning.py`](../../robot/aharobot/planning.py) | Dishes, clothes, tray. Finds no way in a small share of cases where there is one |
| Base and arm moving at once | [`together.py`](../../robot/aharobot/together.py), or [`homebot/meanwhile.py`](../../homebot/meanwhile.py) for skills | Dish chores and the dishwasher. Keeps clear of the robot's own parts only since 1 January 2027 |
| To drive through a furnished room | [`homebot/nav.py`](../../homebot/nav.py) | Floor chores, cat play. Only motions the real base can make |
| To fit through a doorway | [`homebot/narrow.py`](../../homebot/narrow.py) | `drive_to` folds the arms by itself when they're in the way. Give `Navigator` the `door` if the robot starts outside the room |
| A chore as a list of skills | [`homebot/tasks`](../../homebot/tasks), run with `python -m homebot.run` | 11 tasks. The best start for a new one |

## Seeing

| If you need | Use | How far to trust it |
| --- | --- | --- |
| Pictures with the faults of real depth cameras | [`robot/vision/camera.py`](../../robot/vision/camera.py) | All camera runs. Real light and lenses only with `HOMEBOT_LIGHT` |
| A robot that goes by what it has seen | [`homebot/eyes.py`](../../homebot/eyes.py) for skills, [`belief.py`](../../robot/aharobot/belief.py) for scripts | Cat chores, floor, washing, dishes, dishwasher. Its arm joints are known exactly unless [`sim/stress`](../../sim/stress/README.md) says otherwise |
| The map of a home, and where things are in it | [`robot/mapping`](../../robot/mapping/README.md), [`homebot/home_objects.py`](../../homebot/home_objects.py) | Whole simulated houses: [home mapping](home_mapping.md). Lasting names such as `toaster-1`, notes on what couldn't be moved; `rugs.py` says which floor is soft |
| Where the robot stands | [`robot/vision/landmarks.py`](../../robot/vision/landmarks.py) | Most camera runs. Needs a map of the furniture |
| Dishes: on a counter, in a rack, bowls, leaning cutlery | [`locate.py`](../../robot/vision/locate.py), [`racks.py`](../../robot/vision/racks.py), [`bowls.py`](../../robot/vision/bowls.py), [`leaning.py`](../../robot/vision/leaning.py) | Known shapes only |
| Loose things of unknown shape | [`robot/vision/floor.py`](../../robot/vision/floor.py) | Floor chore only |
| Which floor is hard and which is carpet or a rug | [`robot/vision/floor_kind.py`](../../robot/vision/floor_kind.py) | Mopping and home mapping. Photographed materials in simulation only. Judge one room at a time. Doubtful floor counts as carpet, about a fifth of the hard floor |
| How full something is | [`robot/vision/levels.py`](../../robot/vision/levels.py) | Cat's water and food |
| A garment and its corners | [`robot/vision/garment.py`](../../robot/vision/garment.py) | Folding plans, not yet with the whole routine on cloth |

## Scenes and things

| If you need | Use | How far to trust it |
| --- | --- | --- |
| A scene for a homebot task | [`homebot/simple_env.py`](../../homebot/simple_env.py) | Most homebot tasks |
| A furnished room, and things on its floor | [`sim/rooms`](../../sim/rooms) | Floor chores, mopping |
| Real-looking floors, carpets, rugs and mats | [`sim/rooms/floors.py`](../../sim/rooms/floors.py) | They only show: wheels don't climb them, nothing bunches up |
| A way to cover a floor round furniture from spots where the base stands still | [`homebot/coverage.py`](../../homebot/coverage.py) | Mopping. Keeps the wheels off what was done |
| Household things: bowls, cans, sink, tap, trash can, switches, rags, cat | [`sim/household`](../../sim/household) | Each was made for one or two chores. Many sizes and frictions are guesses, named in the file |
| Damp rags: taken from a box, dampened at the tap, soaped, wiped with, dropped in a tub on the tray, emptied into the hamper | [`rags.py`](../../homebot/skills/candidates/rags.py), with the rag in [`cloth.py`](../../sim/household/cloth.py) | Counters and dusting. The rag is a stiff fold with loose ends, and how much water it holds is a guess |
| Small things moved aside and put back | [`set_aside.py`](../../homebot/skills/candidates/set_aside.py) | Counters and dusting. Only things listed as ones that move about |
| A dishwasher with door, racks and button | [`sim/dishwasher_cycle`](../../sim/dishwasher_cycle/README.md) | Dish chores. The force to open the door is assumed |
| Water | [`sim/household/water.py`](../../sim/household/water.py) | A count, not a fluid: no splashes |
| Cloth that folds | [`sim/laundry_folding`](../../sim/laundry_folding/README.md) | **Least.** Seven faults found so far. The last: cloth stretched about ten times too easily (use `--stretch 10 --substeps 20`), so folding results on cloth are unconfirmed |

## Checking

| If you need | Use | How far to trust it |
| --- | --- | --- |
| A failure when the robot touches itself | [`self_check.py`](../../robot/aharobot/self_check.py), built in | Every chore with a `Controller`. Shapes within about 15 mm, mostly 2: it may call a near miss a touch |
| To know what the robot pressed on | The same file, and `no_stray_contact` in homebot tasks | What the hand holds is only reported |
| Why runs failed, in one form, with the motion | [`failures.py`](../../robot/aharobot/failures.py) | New |
| Many layouts, stopped early, failures grouped and with clips | [`tools/batch.py`](../../tools/batch.py) | New |
| Learn how the arms are really put together | [`arm_calibration.py`](../../robot/vision/arm_calibration.py) | Simulation only. For chores by camera |
| Worse guesses: joints, friction, force, weight, a sagging arm | [`sim/stress`](../../sim/stress/README.md) | Dishes, dishwasher, detergent, hand washing, the cat's water and food |
| Limits near people and the cat | `HOMEBOT_PLAN=1`, see [safety](../safety.md) | Built into the shared control |
| Time, compute and tokens of a task | [`tools/devlog.py`](new_task_dev-time_benchmarking.md#logging-a-task) | New |

## Skills

Library skills load by themselves. Candidates only with `--candidates`, until a person promotes them. Some are called by other skills rather than by a task.

<!-- skills: made by tools/parts_table.py -->
| Skill | What it does | File in `homebot/skills/` | State | Tasks that call it |
| --- | --- | --- | --- | --- |
| `printer_gcode` | Send G-code lines to the printer through OctoPrint (e.g. ["G1 Z150 F600"] to raise the print head out of the robot's way) | devices.py | library | clear_print_bed |
| `printer_status` | Read the printer's state and temperatures from OctoPrint | devices.py | library | clear_print_bed |
| `start_print` | Select a G-code file on OctoPrint and start printing it | devices.py | library | clear_print_bed |
| `back_away` | Drive the base straight backwards (keeps the arms still). at_least: where there is no room for all of `distance`, go less far, but no less than this (0: ... | manipulation.py | library | 5 tasks |
| `flex_held` | Bow a two-hand-held flexible sheet: each hand rolls about the sheet's bend line so the outer edges move away from the print side (top surface stretched), then ... | manipulation.py | library |  |
| `hold_over` | Carry a two-hand-held item over a container and tilt it about the line between the hands so that `point` (a feature of the item, its low edge once tilted) ... | manipulation.py | library | clear_print_bed |
| `level_held` | Undo the last hold_over tilt, about the line between the hands | manipulation.py | library | clear_print_bed |
| `peel_about_edge` | Peel a held flat item off a magnetic or pinned fixture by rotating it about one edge (lifting the side the hands hold), then lift it clear of the pins and pull ... | manipulation.py | library | clear_print_bed |
| `pick_tool` | Pick a tool from the tool database at one of its grasp points, and lift it | manipulation.py | library | 7 tasks |
| `press_over_edge` | Bow a two-hand-held flexible sheet by laying its bend line on a bar or edge and pushing both hands down `depth` metres past contact (three-point bending: ... | manipulation.py | library | clear_print_bed |
| `put_back_tool` | Put a held tool back at its home position from the tool database (same orientation it was picked up in) and update its last-seen entry | manipulation.py | library | 4 tasks |
| `seat_on_fixture` | Put a held flat item back on a pinned/magnetic fixture | manipulation.py | library | clear_print_bed |
| `stand_clear` | Move the base, arms as they are, to the nearest spot where the whole robot is outside the space a machine needs while it runs (its keep_clear box in the house ... | manipulation.py | library | clear_print_bed |
| `tuck_arms` | Raise both hands straight up and fold the arms to the carry pose (safe for driving) | manipulation.py | library | 12 tasks |
| `two_hand_grasp` | Grasp an item with both hands at two named grasp points from the tool database (e.g. a sheet's front corner tabs) | manipulation.py | library | clear_print_bed |
| `wipe_area` | Wipe a flat rectangular surface (the tool database's `surface` feature of an item) with the tool in `hand`, in side-to-side rows from front to back | manipulation.py | library | clear_print_bed |
| `inspect_surface` | Photograph a surface and check whether anything is on it; with on_fixture, also that the surface item itself is where it belongs (e.g. the steel sheet on the ... | perception.py | library | clear_print_bed |
| `find_by_camera` | Look for an item where it is usually kept: turn the base if it is too far to the side for the head, point the head at a place `above` metres over it, and take ... | play.py | library | play_with_cat |
| `play_with_wand` | Play with a cat with a wand toy held in one hand: stand still in open floor, make the toy dart away from the cat, twitch, hop and pause, let the cat catch it ... | play.py | library | play_with_cat |
| `go_to` | Drive the base to a named place from the house tool list (kind `place`), arms folded first | tidy.py | library | clear_floor |
| `pick_up` | Pick up a loose thing from wherever it lies, pinching it from above | tidy.py | library | clear_floor |
| `plan_put_back` | Order the things that wait to be put back | tidy.py | library | clear_floor |
| `put_away` | Take a held thing to its home from the house tool list (into a container or onto a surface) | tidy.py | library | clear_floor |
| `put_back_where_found` | Put a held thing back on the floor where survey_loose first found it, turned as it was | tidy.py | library |  |
| `put_down_nearby` | Set a held thing down on the nearest free piece of floor, to have the hand back | tidy.py | library |  |
| `put_in` | Drop a held thing into an open container (hamper, basket, bin) | tidy.py | library |  |
| `put_on` | Set a held thing down on a flat top (table, cabinet, mat), in a free spot, the way up it was found | tidy.py | library |  |
| `restore` | For things set aside for a while | tidy.py | library | clear_floor |
| `run_vacuum` | Start the robot vacuum | tidy.py | library | clear_floor |
| `survey_loose` | List the loose things lying on the floor and remember where each was found | tidy.py | library | clear_floor |
| `carry_dish` | Pinch a dish by its wall from above, carry it to a named place (`to`, a place in the tool list; it may be on the floor) and set it down there | candidates/cans.py | candidate | serve_wet_food |
| `hang_tool` | Hang a held tool back in its stand, coming in from the front | candidates/cans.py | candidate | serve_wet_food |
| `pull_tab_lid` | Open a pull-tab can with a hook: lower the thin toe into the tab's ring until it stands on the lid, slide it under the ring's end, lift the ring round its nose ... | candidates/cans.py | candidate | serve_wet_food |
| `put_in_holder` | Pick a can up from above and put it in a holder: down onto the rail at the holder's entry, tab turned so that the lid will peel towards the entry, then along ... | candidates/cans.py | candidate | serve_wet_food |
| `slide_from_holder` | Slide a can out from under a holder's lips to the free end of its rail, gripped from above across the rim's ends | candidates/cans.py | candidate | serve_wet_food |
| `stir_round` | Take a held spoon once round the inside of a container, close to its wall and bottom, to free what sticks there | candidates/cans.py | candidate | serve_wet_food |
| `take_tool` | Take a hanging tool from its stand: grip the handle from above, lift it off the prongs, bring it out to the front, then up | candidates/cans.py | candidate | serve_wet_food |
| `throw_away` | Drive the base's front wedge onto a trash can's pedal, keep leaning on it, and with the lid up bring the hands over the opening one after the other: a hand in ... | candidates/cans.py | candidate | serve_wet_food |
| `press_soap` | Press a soap bottle's pump once with the shut fingertips | candidates/clean_hands.py | candidate |  |
| `put_on_covers` | Slip covers over one hand's two fingers before a dirty job: push down into them and slide out of the rack | candidates/clean_hands.py | candidate |  |
| `take_off_covers` | Leave one hand's finger covers in their rack after a dirty job: slide in and lift the fingers out | candidates/clean_hands.py | candidate |  |
| `wash_at_sink` | Wash the fingers of one or both hands in the kitchen sink: a squirt of dish soap, scrub in the brush tub, rinse in it under the running tap, and wipe the ... | candidates/clean_hands.py | candidate |  |
| `wash_hand` | Wash one hand's fingers: scrub them in soapy water between brushes, rinse, optionally hold them in sanitizer for soak_s, and dry them on a towel | candidates/clean_hands.py | candidate |  |
| `wipe_on_towel` | Dry one hand's gripping faces on a hanging towel: pinch it and pull down, twice | candidates/clean_hands.py | candidate |  |
| `drag_item` | Slide a thing that stands on the floor to one of its `spots` in the tool list: pinch its rim, ease it up by a few mm to take some weight off the floor, and ... | candidates/drag_item.py | candidate | clean_litter_box |
| `dust_and_tidy` | Dust tops with one hand; with the other, move small things aside once the rest is dusted, dust where they stood and put them back | candidates/dusting.py | candidate | dust_room |
| `dust_damp` | Dust open tops with a slightly damp rag from the sink, a fresh one for each | candidates/dusting.py | candidate | dust_damp |
| `dust_tops` | Stroke a fluffy duster over shelves and other flat tops, round whatever stands on them | candidates/dusting.py | candidate |  |
| `check_lenses` | Look four ways and compare the cameras with each other and, at a place it always stands the same way (at="dock"), with how the same view looked right after ... | candidates/lenses.py | candidate |  |
| `flip_switch` | Find a wall switch by camera, see what kind it is, work it with the closed fingertips, and check by the light itself | candidates/lights.py | candidate |  |
| `lights_back_off` | After the work: turn off what need_light turned on, and nothing else | candidates/lights.py | candidate |  |
| `need_light` | Before work that needs light: measure it, and only if it is too dark turn on the light | candidates/lights.py | candidate | turn_on_light |
| `hang_up_tool` | Put a long-handled tool back in an open holder on the wall: come in square to the wall with the tool hanging, lower its foot to the floor, tip the handle into ... | candidates/mopping.py | candidate | mop_room, mop_room_chairs, mop_room_rugs |
| `let_floor_dry` | Stay off the floor until it is dry, for a job that goes back in after mopping | candidates/mopping.py | candidate | mop_room_chairs, mop_room_rugs |
| `look_around` | Find the robot's own place by the walls and furniture, then where each of these items is | candidates/mopping.py | candidate | mop_room, mop_room_chairs, mop_room_rugs |
| `look_over_floor` | Find out which floor is hard and which is carpet, a rug or a mat, before anything wet goes on it: the robot drives about until it has seen `enough` of the ... | candidates/mopping.py | candidate | mop_room_rugs |
| `look_over_room` | Correct the map of the room: chairs, tables and sofas get shifted by a few centimetres | candidates/mopping.py | candidate | mop_room, mop_room_chairs, mop_room_rugs |
| `mop_floor` | Mop a room with a spray mop held in one hand, pressing its button with the other | candidates/mopping.py | candidate | mop_room, mop_room_chairs, mop_room_rugs |
| `move_furniture` | Take a chair by the top edge of its back with both hands, pull it straight out, drive it to one of its `spots` in the tool list (facing any way, if the spot ... | candidates/move_furniture.py | candidate | mop_room_chairs, mop_room_rugs |
| `fill_at_tap` | Fill a held container at a tap | candidates/pouring.py | candidate | refill_cat_water_and_food |
| `pour_into` | Pour from a held round container into another one by rolling the hand, beside the target so that the rim comes out over its middle | candidates/pouring.py | candidate | refill_cat_water_and_food, serve_wet_food |
| `set_lever` | Move a hinged lever (a tap, a machine's handle) to `deg` from its rest position: grip its end, carry it round its hinge, let go | candidates/pouring.py | candidate |  |
| `slide_back` | Put a held round container back in its place in the tool list, moving it in level from the front (the place may be under a spout or shelf), then draw the hand ... | candidates/pouring.py | candidate | refill_cat_water_and_food |
| `slide_out` | Pick up a round upright container (cup, decanter, jar) by its side with a level hand, bring it straight out towards the robot before lifting it, so that it can ... | candidates/pouring.py | candidate | refill_cat_water_and_food, serve_wet_food |
| `turn_knob` | Turn a two-sided knob whose axis points at the robot by `deg` in all, in strokes: grip, roll the hand, let go, roll back | candidates/pouring.py | candidate | refill_cat_water_and_food |
| `pull_loops_shut` | Cinch a drawstring bag in its can: take each tape loop in turn and pull it up and in over the middle of the can, until it is `height` above the rim or holds ... | candidates/pull_loops_shut.py | candidate | clean_litter_box |
| `dampen_cloth` | Open the tap to a trickle with the free hand, go and draw the rag through the stream, at the speed that gives the dose | candidates/rags.py | candidate |  |
| `drop_used_cloth` | Put a used rag in the open tub on the robot's tray: straight down until most of it is inside, and let go | candidates/rags.py | candidate |  |
| `empty_used_cloths` | Drive up to the hamper, lift the tub off the tray by its handle, carry it level over the hamper, tip it out, shake it, and put it back | candidates/rags.py | candidate |  |
| `fetch_cloth` | Take the next fresh rag out of its box: fingers down on both sides of the fold, pinch, lift it straight out | candidates/rags.py | candidate |  |
| `soap_cloth` | Hold the rag under the soap bottle's spout with one hand and press the pump with the shut fingertips of the other | candidates/rags.py | candidate |  |
| `wipe_counters` | Wipe counters one after the other | candidates/rags.py | candidate | wipe_counters |
| `wipe_top` | Wipe a counter in strokes from the front edge out towards the wall, each beside the last | candidates/rags.py | candidate |  |
| `set_aside` | Move a small thing out of the way: to a free place on `surface` (the top it stands on, or another one) | candidates/set_aside.py | candidate |  |
| `set_back` | Put a thing that was set aside back where it stood, turned as it was | candidates/set_aside.py | candidate |  |
| `sift_out` | Comb a tray of loose grains for lumps, most of which are buried and can't be seen: push the scoop along the floor of the tray in lanes, lift it, shake the ... | candidates/sift_out.py | candidate | clean_litter_box |
<!-- end of skills -->
