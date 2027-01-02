# Real light, real cameras, and light switches

Optional: without `HOMEBOT_LIGHT` every picture is as before, with even light that is always enough. Turn this on once a task works, to see what the light of a
home breaks.

![The same kitchen in nine kinds of light](../../docs/img/real_light.jpg)

## How dark may it be?

These are for the OAK-D on the head, in simulation. Lux is what falls on the counter or floor the robot looks at.

| Light | Lux, about | Like |
| --- | --- | --- |
| Kitchen with the lights on | 100 to 500 | |
| Living room in the evening | 20 to 100 | one or two lamps on |
| Only the TV on | 2 to 10 | |
| A candle 1 m away | 1 | |
| Full moon outdoors | 0.1 to 0.3 | |

| What the robot does | Works down to, driving or working | Standing still | Only its own lamp, room dark |
| --- | --- | --- | --- |
| Find dishes on the counter | 10 lux (16 of 16; at 1 lux 15 of 16, some 2 to 4 cm off) | 1 lux (8 of 8) | fine (8 of 8) |
| Find plates in the racks | 1 lux (12 of 16; 13 of 16 in good light) | 0.1 lux (5 of 6) | **badly (2 of 11)**, turn on the light |
| Find its place at a known kitchen's furniture | 0.3 lux (8 of 9) | 0.03 lux (9 of 9) | fine (9 of 9) |
| Find things on the floor | 30 lux (20 of 21; at 10 lux 14 false finds per room) | 3 lux (20 of 21) | fine (20 of 21) |
| See a pet (tested with a cat) | 1 lux (8 of 9; the same at 0.3 lux but with more false alarms; at 0.1 lux 4 of 9) | 0.03 lux (8 of 9) | fine (8 of 9) |
| See what stands in its way | 30 lux | 10 lux | usable with 300 lumens, good with 1000 |
| Find its place in a mapped house | 1 lux, no clear loss (4 of 24 pictures, against 6 in ideal light) | 1 lux (6 of 24; at 0.1 lux 3) | fine (5 of 24) |
| Find a light switch from 1 m | 1 lux (4 of 4 kinds) | 0.1 lux (1 tried) | fine (12 of 13 rooms) |

"Standing still" takes four pictures of 0.2 s instead of one of 0.033 s, which gathers about 20 times the light. **The levels are right to within a factor
of 2 or 3, not better**: how sensitive the cameras are is estimated (see [below](#how-brightness-is-tied-to-lux)).

In a mapped house one picture alone seldom settles where the robot is, in any light, so it looks round until one does; a right answer was 3 to 4 cm off. One picture
each at 10 and 100 lux gave a wrong place. That was one house, too few pictures to rank the levels. Mapping a house from scratch in the dark, folding clothes, and whole chores in real light weren't run.

What follows from this:

- **Driving in the dark needs a lamp on the robot, not the room's light.** One of 300 lumens (a 3 W LED) is enough to see a cat and find the kitchen. Obstacles
  come out best with 1000 lumens (about 10 W). 50 lumens is too little. Without one, seeing what is in the way ends at 10 to 30 lux, so a dark hallway would stop it. The
  contact cover of the [safety plan](../../docs/safety.md) works in any light.
- **Chores need the room's light, or a stop for each look.** In dim light the robot now takes the longer exposure by itself when it looks (`homebot/eyes.py`; the
  dishwasher scripts need `HOMEBOT_EXPOSURE`). Below about 10 lux, and for the racks whenever only its own lamp is on, it should turn on the light. `need_light` does that.
- **Pets in the dark.** Without the lamp, black shadows under furniture are taken for a cat, about one a look, in hard light from a single lamp. That stops the robot
  for nothing, which is the safe mistake. With its own lamp there were none in 12 looks.

## What else goes wrong

At the brightness each of these gives by itself:

| | Kitchen's place | Things on the floor | Cat |
| --- | --- | --- | --- |
| Evening, ceiling light and lamp | 6 of 6 | 14 of 14, 1 false | 5 of 6, 0 false |
| One table lamp | 6 of 6 | 13 of 14, 15 false | 5 of 6, 9 false |
| Only the TV on | 6 of 6 | 13 of 14, 18 false | 5 of 6, 7 false |
| Grey day, no lamps | 6 of 6 | 14 of 14, 1 false | 2 of 3, 3 false |
| Low sun straight in | 6 of 6 | 14 of 14, 3 false | 1 of 3, 3 false |
| Night, all off | 0 of 6 | 0 of 14 | not run |

Dishes on the counter came out 8 of 8 in the evening, in the sun and by the TV (there one was 26 mm off).

Each room also has a mirror, a dark TV and a window that reflect. No task was seen to fail on a reflection, but few looked straight at one. A mirror in the robot's
path, which looks like open floor, wasn't tested.

## Dirty lenses

With the same dirt on all lenses, at 100 lux:

| | Kitchen's place | Things on the floor | Cat |
| --- | --- | --- | --- |
| Fingerprint | 6 of 6 | 13 of 14 | 5 of 6 |
| Splashes | 6 of 6 | 14 of 14 | 5 of 6 |
| Dust | 6 of 6 | 14 of 14 | 5 of 6 |
| Grease film | 6 of 6 | 12 of 14, 7 false | 5 of 6 |
| Fogged up | **0 of 6** | 10 of 14, 6 false | 4 of 6 |

Dishes on the counter came out 8 of 8 through fingerprints and through grease; the others weren't tried on them.

`check_lenses` (`homebot/skills/candidates/lenses.py`) looks four ways, best once a day from the dock, and asks for a wipe through
[ntfy](../../homebot/alerts.py). It compares the cameras with each other and with how the same view looked right after cleaning
(`robot/vision/lens_check.py`). In pictures of two kitchens, with lamplight on the clean day and daylight on the other, it found a fingerprint on one lens 12 of 12
times, splashes 10 of 12, grease and fog 6 of 6 each (one kitchen), with no false alarm. Light dust it doesn't notice, and it doesn't matter to the tasks either. The cameras on
the wrists can be checked against their own past only, which hasn't been tried.

## Light switches

`flip_switch`, `need_light` and `lights_back_off` are in `homebot/skills/candidates/lights.py`, the finder in `robot/vision/switches.py`.

- It knows four kinds: toggle, rocker, slide dimmer and push button, in the usual US plate. It looks for the plate near where the map has it (within about 25 cm),
  tells its kind by the edges inside, and never touches an outlet or a thermostat.
- If it isn't sure, it looks again straight at the likeliest place, then from closer by and from either side: the edge of a plate in the wall's own colour hardly
  shows from straight ahead. It remembers what kind a switch is once it has worked it.
- It works the switch with closed fingertips and stops if the hand is held back by 6 mm. At a lever or slide it first touches the plate beside it lightly, because
  after driving up it knows the wall only to some 5 mm, and fingertips pressed on the plate stick.
- It checks by the light itself, and tries the other way if nothing changed, as up needn't mean on where two switches work one lamp.
- If that fails, or it isn't sure where it stands, it asks the user through ntfy to turn on a light.

It turned the light on and off again in all 27 rooms tried in even light. In the dark with its own 300 lumen lamp it did so in 12 of 13. In the other one
it couldn't tell where it stood from the door frame in its own lamp's light (the wheels alone were 10 cm off), stepped back twice to look, then stopped and asked for light. Most rooms
were used while fixing it; four weren't, and it worked in those the first time. For an instant it can press with up to 75 N (17 lbf), at the dimmers, far more than a switch needs. All have one switch on a plate by a door; two on one plate, other countries' switches, and pull chains aren't handled. How hard the switches are to
push is a guess (2 to 6 N / 0.4 to 1.3 lbf). A smart bulb or plug avoids all this where the robot often works at night.

## How brightness is tied to lux

`robot/vision/lighting.py` takes the scene's colours and depth from MuJoCo and works out the light itself: lamps have a power in lumens and a pattern (bare bulb,
flat ceiling light, recessed spot, shaded lamp), windows and screens a brightness in cd/m², the sun 40,000 lux square on. Light falls off with distance,
casts shadows, and bounces off walls and furniture. So every point has its lux, and a matt surface its brightness: lux times the share it throws back,
divided by pi. `robot/vision/sensor.py` counts the electrons that gives in each pixel for the lens, pixel size and exposure, and adds noise, blur, stray light,
darker corners and dirt. A test holds a single bulb to the textbook value within 5%. Measured homes agree with the presets in size: median
104 lux at the eye in kitchens, 23 in living rooms, 2 with only the TV on
([US Department of Energy, 30 homes](https://www.energy.gov/sites/prod/files/2018/07/f53/Home%20Nighttime%20Light%20Exposures.pdf)).

**Estimated, not measured:** how many photons the sensors catch, their noise, everything about the lenses, how shiny things are, and how dirt smears light
(after Gu et al., "Removing image artifacts due to dirty camera lenses and thin occluders", SIGGRAPH Asia 2009). **Left out:** the blur of moving while the shutter is open (7 pixels at
0.2 m/s and 1 m away, so drive slower in the dark or use the lamp), flicker, coloured walls tinting each other more than roughly, and infrared.

To settle the factor of 2 or 3 on a real OAK-D: photograph a sheet of paper at a known lux (a phone app will do), and read the exposure time and gain.

## Running it

```bash
export MUJOCO_GL=egl HOMEBOT_HEAD=oakd
HOMEBOT_LIGHT=evening python ...            # any task with cameras. Also: spots lamp tv day sun night dark plain
HOMEBOT_LIGHT=plain HOMEBOT_LUX=10 ...      # one ceiling light, this much on the work spot
HOMEBOT_LAMP=300 ...                        # lumens of a lamp on the robot's head
HOMEBOT_EXPOSURE=0.2 HOMEBOT_FRAMES=4 ...   # as if standing still
HOMEBOT_LENS=left:fingerprint ...           # or grease splash dust fog; colour, left, right, wrist or all

python sim/lighting/light_levels.py --task floor --lux 100 10 1       # dishes racks place floor cat garments
python sim/lighting/getting_about.py see --house 5 --lux 100 10 1     # obstacles; `find` for finding its place on a map
HOMEBOT_EYES=1 HOMEBOT_LIGHT=night HOMEBOT_LAMP=300 python -m homebot.run turn_on_light --candidates --robot tall_onepost --seeds 0 1 2 3
```

A picture takes three to five times as long as without (about 20 s for a stereo one on two CPU cores).
