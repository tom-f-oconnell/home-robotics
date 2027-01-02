/// Looking through the robot's cameras, and driving it slowly while a button is held.
library;

import 'dart:async';

import 'package:material_ui/material_ui.dart';

import 'robot.dart';

class DriveScreen extends StatefulWidget {
  const DriveScreen(this.robot, {super.key});
  final Robot robot;

  @override
  State<DriveScreen> createState() => _DriveScreenState();
}

class _DriveScreenState extends State<DriveScreen> with WidgetsBindingObserver {
  Robot get r => widget.robot;
  String _cam = 'head_cam';
  final _held = <int, (double, double)>{}; // finger -> ahead, turn
  Timer? _say, _tick;
  bool _was = false, _asking = false, _away = false;
  String? _why;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    r.addListener(_changed);
    _tick = Timer.periodic(const Duration(seconds: 1), (_) => setState(() {})); // the picture's age
    r.picture.value = null;
    r.noDriving = null;
    _changed();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    r.removeListener(_changed);
    _tick?.cancel();
    _letGo();
    r.lookAway();
    super.dispose();
  }

  /// In the background no finger is on a button, whatever the phone last said, and nobody looks.
  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    _away = state != AppLifecycleState.resumed;
    if (_away) _letGo();
    _watch();
  }

  void _changed() {
    if (r.reachable != _was) {
      _was = r.reachable;
      _was ? _watch() : _letGo();
    }
    if (_held.isNotEmpty && !_can) _letGo();
    if (mounted) setState(() {});
  }

  Future<void> _watch() async {
    if (_away) return r.lookAway();
    final a = await r.ask('watch', {'cam': _cam});
    if (mounted) setState(() => _why = a.ok ? null : a.why);
  }

  bool get _awake => r.cameras.isNotEmpty && r.robot['stands_by'] == true;
  bool get _can => r.reachable && r.robot['can_drive'] == true;

  void _send() {
    var ahead = 0.0, turn = 0.0;
    for (final (a, t) in _held.values) {
      ahead += a;
      turn += t;
    }
    r.drive(ahead.clamp(-1, 1), turn.clamp(-1, 1));
  }

  void _hold(int finger, (double, double) way) {
    if (!_can) return;
    _held[finger] = way;
    _send();
    _say ??= Timer.periodic(const Duration(milliseconds: 100), (_) => _send());
    setState(() {});
  }

  void _release(int finger) {
    if (_held.remove(finger) == null) return;
    _held.isEmpty ? _letGo() : _send();
    if (mounted) setState(() {});
  }

  void _letGo() {
    _say?.cancel();
    if (_say != null) r.drive(0, 0);
    _say = null;
    _held.clear();
  }

  Future<void> _ask(String what) async {
    setState(() => _asking = true);
    final a = await r.ask(what);
    if (mounted) {
      setState(() {
        _asking = false;
        _why = a.ok ? null : a.why;
      });
    }
  }

  (String, String?) get _words {
    if (!r.reachable) return ('The robot can\'t be reached. It stands still.', null);
    if (_held.isNotEmpty && r.robot['blocked'] != null) return ('It stops here: ${r.robot['blocked']} is in the way.', null);
    if (r.noDriving != null) return ('${r.noDriving}.', null);
    if (r.state == 'paused' && !_can) return ('It is on its way to the dock. Let it go on, or drive it from there.', null);
    if (r.state == 'paused') return ('Hold a button to drive. The chore can only go on from where it paused.', null);
    if (r.state == 'standing' && _awake) return ('Hold a button to drive. It stops when you let go.', null);
    if (const ['docked', 'standing', 'crashed'].contains(r.state)) return ('The robot is asleep. It folds its arms when it wakes up.', 'wake');
    if (r.state == 'starting') return ('Getting ready', null);
    if (const ['working', 'going home'].contains(r.state)) return ('The robot is busy. Pause it to drive.', 'pause');
    return ('In a moment', null);
  }

  Widget _pad(IconData icon, String name, (double, double) way) {
    final on = _held.containsValue(way), s = Theme.of(context).colorScheme;
    return Semantics(
      button: true,
      label: name,
      child: Listener(
        key: Key(name),
        onPointerDown: (e) => _hold(e.pointer, way),
        onPointerUp: (e) => _release(e.pointer),
        onPointerCancel: (e) => _release(e.pointer),
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 80),
          width: 84,
          height: 84,
          margin: const EdgeInsets.all(5),
          decoration: BoxDecoration(
            color: !_can
                ? s.onSurface.withValues(alpha: 0.06)
                : on
                ? s.primary
                : s.primaryContainer,
            borderRadius: BorderRadius.circular(26),
          ),
          child: Icon(
            icon,
            size: 42,
            color: !_can
                ? s.onSurface.withValues(alpha: 0.3)
                : on
                ? s.onPrimary
                : s.onPrimaryContainer,
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme, s = Theme.of(context).colorScheme;
    final (words, button) = _words;
    return Scaffold(
      appBar: AppBar(title: const Text('Camera and driving'), backgroundColor: s.surface),
      body: SafeArea(
        child: Column(
          children: [
            ValueListenableBuilder(
              valueListenable: r.picture,
              builder: (context, p, _) {
                final old = p == null || p.cam != _cam || p.age.elapsedMilliseconds > 1800 || !r.reachable;
                return ConstrainedBox(
                  constraints: BoxConstraints(maxHeight: MediaQuery.sizeOf(context).height * 0.42),
                  child: AspectRatio(
                    aspectRatio: p?.shape ?? 16 / 9,
                    child: ColoredBox(
                      color: Colors.black,
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          if (p != null && p.cam == _cam) Image.memory(p.jpeg, gaplessPlayback: true, fit: BoxFit.contain),
                          if (old)
                            Center(
                              child: Container(
                                padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                                decoration: BoxDecoration(color: const Color(0xCC000000), borderRadius: BorderRadius.circular(20)),
                                child: Text(
                                  _why ??
                                      (!_awake
                                          ? 'The cameras are off'
                                          : p == null || p.cam != _cam
                                          ? 'Waiting for a picture'
                                          : '${p.age.elapsed.inSeconds} s old'),
                                  textAlign: TextAlign.center,
                                  style: const TextStyle(color: Colors.white),
                                ),
                              ),
                            ),
                        ],
                      ),
                    ),
                  ),
                );
              },
            ),
            if (r.cameras.isNotEmpty)
              SingleChildScrollView(
                scrollDirection: Axis.horizontal,
                padding: const EdgeInsets.fromLTRB(16, 10, 16, 0),
                child: Row(
                  children: [
                    for (final c in r.cameras.entries)
                      Padding(
                        padding: const EdgeInsets.only(right: 8),
                        child: ChoiceChip(
                          label: Text(c.value),
                          selected: c.key == _cam,
                          onSelected: (_) {
                            setState(() => _cam = c.key);
                            _watch();
                          },
                        ),
                      ),
                  ],
                ),
              ),
            Expanded(
              child: Center(
                child: SingleChildScrollView(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 8),
                        child: Text(words, textAlign: TextAlign.center, style: t.bodyLarge),
                      ),
                      if (button != null)
                        Padding(
                          padding: const EdgeInsets.only(bottom: 8),
                          child: FilledButton.icon(
                            onPressed: _asking ? null : () => _ask(button),
                            icon: Icon(button == 'pause' ? Icons.pause_rounded : Icons.power_settings_new),
                            label: Text(button == 'pause' ? 'Pause' : 'Wake it up'),
                          ),
                        ),
                      _pad(Icons.arrow_upward_rounded, 'Ahead', (1, 0)),
                      Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [_pad(Icons.rotate_left_rounded, 'Turn left', (0, 1)), _pad(Icons.arrow_downward_rounded, 'Back', (-1, 0)), _pad(Icons.rotate_right_rounded, 'Turn right', (0, -1))],
                      ),
                    ],
                  ),
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(20, 4, 20, 10),
              child: Text(
                'It keeps to your zones and stays clear of what it knows. It doesn\'t know of a pet or a new bag: watch the way. Not an emergency stop. That is the button on the robot.',
                textAlign: TextAlign.center,
                style: t.bodySmall?.copyWith(color: s.onSurfaceVariant),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
