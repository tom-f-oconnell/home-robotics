/// The computer that helps the robot think, and how good the lines between phone, robot and helper are.
library;

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'look.dart';
import 'pair_screen.dart';
import 'robot.dart';

class HelperSheet extends StatefulWidget {
  const HelperSheet(this.robot, {super.key});
  final Robot robot;

  @override
  State<HelperSheet> createState() => _HelperSheetState();
}

class _HelperSheetState extends State<HelperSheet> {
  Robot get r => widget.robot;
  bool _scanning = false, _busy = false;
  String? _why;
  List<(String, String)> _times = [];

  Future<void> _link(String code) async {
    setState(() {
      _busy = true;
      _why = null;
    });
    final a = await r.ask('helper', {'code': code}, const Duration(seconds: 25));
    if (!mounted) return;
    setState(() {
      _busy = _scanning = false;
      _why = a.ok ? null : a.why;
    });
  }

  /// Times both lines with the real programs: 30 questions from here to the robot, then what the robot finds on its way to the helper.
  Future<void> _test() async {
    setState(() {
      _busy = true;
      _why = null;
      _times = [];
    });
    final ms = <double>[];
    var lost = 0;
    for (var i = 0; i < 30 && mounted; i++) {
      final t = Stopwatch()..start();
      final a = await r.ask('ping', const {}, const Duration(seconds: 2));
      a.ok ? ms.add(t.elapsedMicroseconds / 1000) : lost++;
      await Future<void>.delayed(const Duration(milliseconds: 100));
    }
    ms.sort();
    final out = [
      ('Phone to robot and back', ms.isEmpty ? 'no answer' : '${_ms(ms[ms.length ~/ 2])} usually, ${_ms(ms.last)} at worst'),
      if (lost > 0) ('Lost', '$lost of 30'),
    ];
    if (r.helper != null) {
      final a = await r.ask('helper', {'test': true}, const Duration(seconds: 90));
      final t = a.more['test'] as Map<String, dynamic>?;
      if (t == null || t['ok'] != true) {
        out.add(('Robot to helper', t?['why'] as String? ?? a.why));
      } else {
        out
          ..add(('Robot to helper and back', '${_ms(t['small_ms'] as num)} usually, ${_ms(t['worst_ms'] as num)} at worst'))
          ..add(('One picture, 4 MB', '${t['picture_s']} s, ${t['mb_s']} MB/s'));
      }
    }
    if (mounted) {
      setState(() {
        _busy = false;
        _times = out;
      });
    }
  }

  static String _ms(num v) => v < 10 ? '${v.toStringAsFixed(1)} ms' : '${v.round()} ms';

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme, s = Theme.of(context).colorScheme;
    return ListenableBuilder(
      listenable: r,
      builder: (context, _) {
        final h = r.helper;
        final (icon, colour, words) = switch (h?['state']) {
          'ready' => (Icons.check_circle_outline, teal, 'Ready'),
          'refused' => (Icons.error_outline, amber, '${h!['why']}'),
          'away' => (Icons.cloud_off_outlined, amber, 'Not reachable. The robot thinks alone, more slowly.'),
          _ => (Icons.hourglass_empty, s.onSurfaceVariant, 'Looking for it'),
        };
        return SingleChildScrollView(
          padding: EdgeInsets.fromLTRB(20, 0, 20, 24 + MediaQuery.viewInsetsOf(context).bottom),
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Text('Helper and connection', style: t.titleLarge?.copyWith(fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),
            if (h == null || _scanning) ...[
              Text('A computer in your home can do the heavy thinking for the robot. Start the helper on it with --pair, and scan the code that it shows.', style: t.bodyMedium?.copyWith(color: s.onSurfaceVariant)),
              const SizedBox(height: 12),
              if (_busy && _times.isEmpty) const Center(child: CircularProgressIndicator()) else if (_scanning) CodeReader(what: 'helper', onCode: (_, text) => _link(text)) else FilledButton.icon(onPressed: () => setState(() => _scanning = true), icon: const Icon(Icons.qr_code_scanner), label: const Text('Link a helper')),
            ] else
              ListTile(
                contentPadding: EdgeInsets.zero,
                leading: Icon(icon, color: colour),
                title: Text('${h['name']}'),
                subtitle: Text(words),
                trailing: TextButton(onPressed: _busy ? null : () => r.ask('helper', {'forget': true}), child: const Text('Remove')),
              ),
            if (_why != null) Padding(padding: const EdgeInsets.only(top: 8), child: Text('$_why.', style: t.bodyMedium?.copyWith(color: s.error))),
            const SizedBox(height: 12),
            for (final (what, how) in _times)
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 4),
                child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [Expanded(flex: 2, child: Text(what, style: t.bodyMedium)), Expanded(flex: 3, child: Text(how, style: t.bodyMedium?.copyWith(fontWeight: FontWeight.w600)))]),
              ),
            if (!_scanning)
              OutlinedButton.icon(
                onPressed: _busy || !r.reachable ? null : _test,
                icon: const Icon(Icons.speed),
                label: Text(_busy ? 'Measuring' : 'Test the connection'),
              ),
            if (_times.isNotEmpty) TextButton(onPressed: () => Clipboard.setData(ClipboardData(text: [for (final (a, b) in _times) '$a: $b'].join('\n'))), child: const Text('Copy the results')),
          ]),
        );
      },
    );
  }
}
