import 'package:flutter/foundation.dart';
import 'package:material_ui/material_ui.dart';

import 'home_screen.dart';
import 'look.dart';
import 'pair_screen.dart';
import 'paired.dart';
import 'push.dart';
import 'robot.dart';

/// Where the plain line goes: as a page, to where the page came from; else with --dart-define=HUB=127.0.0.1:8130, for trying things out. Null: only a paired robot will do.
Uri? plainHub() {
  const given = String.fromEnvironment('HUB');
  if (given != '') return Uri.parse('ws://$given/ws');
  if (kIsWeb) return Uri.base.replace(scheme: Uri.base.scheme == 'https' ? 'wss' : 'ws', path: '/ws', query: '', fragment: '');
  return null;
}

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final plain = plainHub();
  final known = plain == null ? await KeyDrawer.load() : null;
  runApp(HomebotApp(plain != null
      ? (Robot(plain)..start())
      : known != null
          ? (Robot.paired(known, onIn: KeyDrawer.save)..start())
          : null));
}

class HomebotApp extends StatefulWidget {
  const HomebotApp(this.robot, {super.key});

  /// Null: this phone isn't paired yet.
  final Robot? robot;

  @override
  State<HomebotApp> createState() => _HomebotAppState();
}

class _HomebotAppState extends State<HomebotApp> {
  late Robot? _robot = widget.robot;
  Push? _push;

  @override
  void initState() {
    super.initState();
    _reach();
  }

  void _reach() {
    _push?.dispose();
    _push = _robot?.paired == null ? null : Push(_robot!);
  }

  @override
  void dispose() {
    _push?.dispose();
    super.dispose();
  }

  Future<void> _forget() async {
    await KeyDrawer.forget();
    final old = _robot;
    setState(() => _robot = null);
    _reach();
    WidgetsBinding.instance.addPostFrameCallback((_) => old?.dispose());
  }

  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'Robot',
        debugShowCheckedModeBanner: false,
        theme: theme(Brightness.light),
        darkTheme: theme(Brightness.dark),
        home: _robot == null ? PairScreen((r) {
                setState(() => _robot = r);
                _reach();
              }) : HomeScreen(_robot!, key: ObjectKey(_robot), onForget: _robot!.paired == null ? null : _forget),
      );
}
