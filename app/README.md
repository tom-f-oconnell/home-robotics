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

### On an iPhone

`.github/workflows/iphone.yml` signs the app on GitHub's computers and sends it to TestFlight. It hasn't been run yet, because it needs a paid Apple developer account:

1. In App Store Connect, register an identifier of your own (with Push Notifications) and make a new app with it.
2. Make an API key there, and put it and the team's id into the repository's secrets. The file's first lines name all four.
3. On GitHub: Actions > iphone > Run workflow, with the identifier. The app then shows up in TestFlight.

### Alerts on a locked phone

The Android and the iPhone app get them through Google's push service, once the robot has a Google project: [homebot/app/README.md](../homebot/app/README.md#alerts). Nothing of a project is built into the app.

## Files

| File | What |
| --- | --- |
| `lib/robot.dart` | What the app knows, and the line to the hub |
| `lib/map_view.dart` | The map |
| `lib/home_screen.dart` | The main screen and its sheets |
| `lib/paired.dart`, `lib/pinned_io.dart` | The encrypted line, keys, and finding the robot in the Wi-Fi |
| `lib/pair_screen.dart`, `lib/helper_sheet.dart` | Scanning codes, phones, the helper, timing the connection |
| `lib/vacuum_sheet.dart` | The question after the floor is clear, and linking Home Assistant |
| `lib/wifi.dart` | Bringing a robot into the Wi-Fi over Bluetooth |
| `lib/push.dart` | Alerts while the app is shut |
| `lib/edit_screen.dart` | Rooms and zones |
| `lib/look.dart` | Colours, icons, words |

Roboto in `fonts/` is from Google, under the Apache licence 2.0.
