# The phone app

Map, things, path, chores, pause and alerts of the home robot, on a phone. One Flutter program: a page in the phone's browser, an Android app and, once it is signed, an iPhone app.
It talks to the hub on the robot, [`homebot/app`](../homebot/app/README.md), and to nothing else.

**The app's buttons are not an emergency stop.** They need a phone, Wi-Fi and working software. The app says so on its main screen.

## Build it

Needs [Flutter 3.50](https://docs.flutter.dev/get-started/install).

```bash
cd app
flutter build web --release --no-web-resources-cdn      # the page. The hub serves it from app/build/web
flutter test                                            # the app against a made-up hub
flutter run -d linux --dart-define=HUB=127.0.0.1:8130   # in a window on a Linux computer
```

Without Flutter: GitHub builds the page and an Android app at every change, [under "app"](https://github.com/tom-f-oconnell/home-robotics/actions/workflows/app.yml). Downloading them needs a GitHub account.
Unpack the page to `app/build/web`.

## Files

| File | What |
| --- | --- |
| `lib/robot.dart` | What the app knows, and the line to the hub |
| `lib/map_view.dart` | The map |
| `lib/home_screen.dart` | The main screen and its sheets |
| `lib/paired.dart`, `lib/pinned_io.dart` | The encrypted line, keys, and finding the robot in the Wi-Fi |
| `lib/pair_screen.dart`, `lib/helper_sheet.dart` | Scanning codes, phones, the helper, timing the connection |
| `lib/vacuum_sheet.dart` | The question after the floor is clear, and linking Home Assistant |
| `lib/edit_screen.dart` | Rooms and zones |
| `lib/look.dart` | Colours, icons, words |

Roboto in `fonts/` is from Google, under the Apache licence 2.0.
