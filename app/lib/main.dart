import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import 'home_screen.dart';
import 'look.dart';
import 'robot.dart';

/// Where the hub is: as a page, where the page came from; else from --dart-define=HUB=192.168.1.20:8130.
Uri hubAddress() {
  const given = String.fromEnvironment('HUB');
  if (given != '') return Uri.parse('ws://$given/ws');
  if (kIsWeb) return Uri.base.replace(scheme: Uri.base.scheme == 'https' ? 'wss' : 'ws', path: '/ws', query: '', fragment: '');
  return Uri.parse('ws://127.0.0.1:8130/ws');
}

void main() => runApp(HomebotApp(Robot(hubAddress())..start()));

class HomebotApp extends StatelessWidget {
  const HomebotApp(this.robot, {super.key});
  final Robot robot;

  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'Robot',
        debugShowCheckedModeBanner: false,
        theme: theme(Brightness.light),
        darkTheme: theme(Brightness.dark),
        home: HomeScreen(robot),
      );
}
