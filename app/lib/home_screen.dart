/// The main screen: the map, what the robot is doing, and its buttons.
library;

import 'dart:async';
import 'dart:convert';

import 'package:material_ui/material_ui.dart';

import 'drive_screen.dart';
import 'edit_screen.dart';
import 'helper_sheet.dart';
import 'look.dart';
import 'map_view.dart';
import 'pair_screen.dart';
import 'robot.dart';
import 'vacuum_sheet.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen(this.robot, {this.onForget, super.key});
  final Robot robot;
  final VoidCallback? onForget; // null on the plain page, which isn't paired

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  Robot get r => widget.robot;
  String? _picked;
  String? _asking; // the button that waits for the robot's answer
  ({double x, double y})? _look;

  /// Abort holds the robot still first, and only then asks.
  Future<void> _abort() async {
    if (r.state != 'paused') _ask('pause');
    final held = r.held.values.toSet().join(' and the '), finish = r.robot['finish'] as String?;
    final go = await showDialog<String>(
        context: context,
        builder: (context) => AlertDialog(
              icon: const Icon(Icons.stop_circle_outlined),
              title: const Text('End the chore?'),
              content: Text('${finish != null ? 'It finishes $finish first, folds its arms' : held.isEmpty ? 'It folds its arms' : 'It puts the $held down on the nearest clear place'} and stays where it is. The chore can\'t be resumed after that.'),
              actionsOverflowButtonSpacing: 4,
              actions: [
                TextButton(onPressed: () => Navigator.pop(context, 'resume'), child: const Text('Go on')),
                TextButton(onPressed: () => Navigator.pop(context), child: const Text('Stay paused')),
                FilledButton(style: FilledButton.styleFrom(backgroundColor: amber, minimumSize: const Size(0, 44)), onPressed: () => Navigator.pop(context, 'abort'), child: const Text('End it')),
              ],
            ));
    if (go != null) await _ask(go);
  }

  Future<void> _ask(String what, [Map<String, dynamic> more = const {}]) async {
    setState(() => _asking = what);
    final a = await r.ask(what, more);
    if (!mounted) return;
    setState(() => _asking = null);
    if (!a.ok) {
      ScaffoldMessenger.of(context)
        ..hideCurrentSnackBar()
        ..showSnackBar(SnackBar(content: Text(a.why), behavior: SnackBarBehavior.floating));
    }
  }

  Future<T?> _sheet<T>(Widget Function(BuildContext) w) => showModalBottomSheet<T>(
      context: context, isScrollControlled: true, showDragHandle: true, useSafeArea: true, constraints: const BoxConstraints(maxWidth: 560), builder: w);

  Future<void> _thing(Thing t) async {
    setState(() => _picked = t.id);
    await _sheet((_) => ThingSheet(r, t.id));
    if (mounted) setState(() => _picked = null);
  }

  Future<void> _chores() async {
    final c = await _sheet<Chore>((_) => ChoresSheet(r));
    if (c != null) await _ask('start', {'chore': c.id});
  }

  Future<void> _alerts() async {
    final a = await _sheet<Alert>((_) => AlertsSheet(r));
    r.ask('read');
    if (a?.x != null && mounted) {
      setState(() => _look = (x: a!.x!, y: a.y!));
      Timer(const Duration(seconds: 6), () {
        if (mounted) setState(() => _look = null);
      });
    }
  }

  void _edit([String? zone]) => Navigator.push(context, MaterialPageRoute<void>(builder: (_) => EditScreen(r, zone: zone)));

  Future<void> _forget() async {
    final yes = await showDialog<bool>(
        context: context,
        builder: (context) => AlertDialog(
              title: const Text('Forget this robot?'),
              content: const Text('To steer it again, this phone needs a new code from another paired phone, or the one on the robot if no other phone is paired.'),
              actions: [TextButton(onPressed: () => Navigator.pop(context), child: const Text('Keep it')), FilledButton(onPressed: () => Navigator.pop(context, true), child: const Text('Forget it'))],
            ));
    if (yes != true) return;
    if (r.reachable) await r.ask('remove_phone', {'phone': r.paired!.phone});
    widget.onForget!();
  }

  void _icon(Map<String, dynamic> i) {
    final c = r.chore(i['chore'] as String?);
    final result = switch (i['result']) { 'done' => 'Finished', 'partly' => 'Finished, but not everything worked', 'crashed' => 'Its program crashed', 'aborted' => 'Ended early', _ => 'Under way' };
    final min = i['minutes'] == null ? '' : ', ${i['minutes']} min';
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(SnackBar(content: Text('${c?.title ?? 'Chore'}: $result$min'), behavior: SnackBarBehavior.floating));
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
        listenable: r,
        builder: (context, _) => Scaffold(
          body: SafeArea(
            bottom: false,
            child: Column(children: [
              _top(context),
              Expanded(child: MapView(r, onThing: _thing, onIcon: _icon, onZone: (z) => _edit(z.id), picked: _picked, look: _look)),
              _bottom(context),
            ]),
          ),
        ),
      );

  Widget _top(BuildContext context) {
    final t = Theme.of(context).textTheme, s = Theme.of(context).colorScheme;
    return Padding(
      padding: const EdgeInsets.fromLTRB(20, 10, 8, 4),
      child: Row(children: [
        Expanded(
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Text(r.paired?.name ?? 'Robot', style: t.titleLarge?.copyWith(fontWeight: FontWeight.w700)),
            if (r.hub['simulated'] == true) Text('Simulated', style: t.bodySmall?.copyWith(color: s.onSurfaceVariant)),
          ]),
        ),
        if (r.everReached) BatteryChip(r.battery, r.charging),
        IconButton(tooltip: 'Camera and driving', onPressed: () => Navigator.push(context, MaterialPageRoute<void>(builder: (_) => DriveScreen(r))), icon: const Icon(Icons.videocam_outlined)),
        if (r.map != null) IconButton(tooltip: 'Edit map', onPressed: _edit, icon: const Icon(Icons.edit_location_alt_outlined)),
        IconButton(
          tooltip: 'Alerts',
          onPressed: _alerts,
          icon: Badge(isLabelVisible: r.unread > 0, label: Text('${r.unread}'), backgroundColor: amber, child: const Icon(Icons.notifications_outlined)),
        ),
        if (widget.onForget != null)
          PopupMenuButton<String>(
            tooltip: 'More',
            onSelected: (v) => switch (v) { 'phones' => _sheet<void>((_) => PhonesSheet(r)), 'helper' => _sheet<void>((_) => HelperSheet(r)), 'vacuum' => _sheet<void>((_) => VacuumSheet(r)), _ => _forget() },
            itemBuilder: (_) => const [PopupMenuItem(value: 'phones', child: Text('Phones')), PopupMenuItem(value: 'helper', child: Text('Helper and connection')), PopupMenuItem(value: 'vacuum', child: Text('Robot vacuum')), PopupMenuItem(value: 'forget', child: Text('Forget this robot'))],
          ),
      ]),
    );
  }

  /// One line on what it does now, and one below it on what goes with that.
  (String, String) _words() {
    final chore = r.chore(r.robot['chore'] as String?)?.title ?? '';
    final step = r.robot['step'] as String? ?? '';
    final held = r.held.isEmpty ? '' : 'Holding the ${r.held.values.toSet().join(' and the ')}';
    if (r.out != null) return ('Not let in', '${r.out}.');
    if (!r.reachable) {
      if (!r.everReached) return ('Looking for the robot', 'Is this phone in the same Wi-Fi?');
      return ('Out of reach${r.lostAt == null ? '' : ' since ${clock(r.lostAt!)}'}', 'A chore that was running carries on without the phone.');
    }
    return switch (r.state) {
      'docked' => (r.charging && r.battery < 100 ? 'On the dock, charging' : 'On the dock', 'Ready for a chore'),
      'starting' => ('Getting ready', chore),
      'working' => (chore, step),
      'pausing' => ('Pausing', held),
      'paused' => (r.robot['why'] == null ? 'Paused' : 'Stopped ${r.robot['why']}', [chore, if (held.isNotEmpty) held].join('. ')),
      'resuming' => ('Going on', chore),
      'aborting' when r.robot['finish'] != null => ('Ending the chore', 'First ${r.robot['finish']}'),
      'aborting' => ('Stopping', held),
      'putting down' => ('Ending the chore', held.isEmpty ? 'Folding its arms' : '$held, looking for a clear place'),
      'going home' => ('Going to its dock', ''),
      'standing' when r.robot['driving'] == true => ('Driven by hand', ''),
      'standing' => ('Standing still', 'Ready for a chore, or to go to its dock'),
      'crashed' => ('The chore stopped by itself', held.isEmpty ? 'Its program crashed. The robot stands where it was.' : '$held. Look at the robot before you go on.'),
      _ => (r.state, ''),
    };
  }

  Widget _bottom(BuildContext context) {
    final t = Theme.of(context).textTheme, s = Theme.of(context).colorScheme;
    final (head, more) = _words();
    return Material(
      color: s.surface,
      elevation: 3,
      borderRadius: const BorderRadius.vertical(top: Radius.circular(24)),
      child: SafeArea(
        top: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(20, 16, 20, 10),
          child: Column(mainAxisSize: MainAxisSize.min, crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Text(head, style: t.titleMedium?.copyWith(fontWeight: FontWeight.w700), maxLines: 1, overflow: TextOverflow.ellipsis),
            SizedBox(height: 20, child: Text(more, style: t.bodyMedium?.copyWith(color: s.onSurfaceVariant), maxLines: 1, overflow: TextOverflow.ellipsis)),
            if (r.reachable && r.vacuum['now'] != null) VacuumCard(r, _ask),
            const SizedBox(height: 12),
            Row(children: _buttons(context)),
            const SizedBox(height: 8),
            Text('Not an emergency stop. That is the button on the robot.', textAlign: TextAlign.center, style: t.bodySmall?.copyWith(color: s.onSurfaceVariant)),
          ]),
        ),
      ),
    );
  }

  List<Widget> _buttons(BuildContext context) {
    final can = r.reachable && _asking == null;
    Widget big(String label, IconData icon, String what, VoidCallback go, {bool on = true}) => Expanded(
          child: FilledButton.icon(
              onPressed: can && on ? go : null,
              icon: _asking == what ? const SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2)) : Icon(icon),
              label: Text(label)),
        );
    Widget small(String label, IconData icon, String what, VoidCallback go, {bool warn = false}) => Expanded(
          child: OutlinedButton.icon(
              style: warn ? OutlinedButton.styleFrom(foregroundColor: amber, side: const BorderSide(color: amber)) : null, onPressed: can ? go : null, icon: Icon(icon), label: Text(label)),
        );
    const gap = SizedBox(width: 12);
    final dock = small('Dock', dockIcon, 'dock', () => _ask('dock'));
    if (r.state == 'standing' && r.robot['stands_by'] == true) return [big('Go to dock', dockIcon, 'dock', () => _ask('dock')), gap, small('Chores', Icons.list_rounded, 'start', _chores)];
    if (!r.busy) return [big('Start a chore', Icons.play_arrow_rounded, 'start', _chores, on: r.chores.isNotEmpty && r.state != 'unknown')];
    return [
      if (r.state == 'paused')
        big('Resume', Icons.play_arrow_rounded, 'resume', () => _ask('resume'))
      else
        big('Pause', Icons.pause_rounded, 'pause', () => _ask('pause'), on: !const ['pausing', 'aborting'].contains(r.state)),
      if (const ['working', 'pausing', 'paused', 'resuming'].contains(r.state)) ...[gap, small('Abort', Icons.stop_rounded, 'abort', _abort, warn: true)],
      if (r.state == 'working') ...[gap, dock],
    ];
  }
}

class BatteryChip extends StatelessWidget {
  const BatteryChip(this.percent, this.charging, {super.key});
  final int percent;
  final bool charging;

  @override
  Widget build(BuildContext context) {
    final low = percent < 20 && !charging, c = low ? Theme.of(context).colorScheme.error : Theme.of(context).colorScheme.onSurface;
    final icon = charging ? Icons.battery_charging_full : [Icons.battery_1_bar, Icons.battery_3_bar, Icons.battery_5_bar, Icons.battery_full][(percent / 26).floor().clamp(0, 3)];
    return Semantics(
      label: 'Battery $percent percent${charging ? ', charging' : ''}',
      excludeSemantics: true,
      child: Row(mainAxisSize: MainAxisSize.min, children: [Icon(icon, color: c, size: 20), const SizedBox(width: 2), Text('$percent%', style: TextStyle(color: c, fontWeight: FontWeight.w500))]),
    );
  }
}

class ChoresSheet extends StatelessWidget {
  const ChoresSheet(this.r, {super.key});
  final Robot r;

  @override
  Widget build(BuildContext context) => ListView(shrinkWrap: true, padding: const EdgeInsets.fromLTRB(8, 0, 8, 20), children: [
        Padding(padding: const EdgeInsets.fromLTRB(16, 0, 16, 8), child: Text('Start a chore', style: Theme.of(context).textTheme.titleLarge)),
        for (final c in r.chores)
          ListTile(
            leading: CircleAvatar(backgroundColor: choreColor(c.icon), foregroundColor: Colors.white, child: Icon(choreIcon(c.icon))),
            title: Text(c.title),
            subtitle: c.minutes == null ? null : Text('About ${c.minutes} min'),
            trailing: const Icon(Icons.play_arrow_rounded),
            onTap: () => Navigator.pop(context, c),
          ),
      ]);
}

class AlertsSheet extends StatelessWidget {
  const AlertsSheet(this.r, {super.key});
  final Robot r;

  @override
  Widget build(BuildContext context) => ListenableBuilder(
      listenable: r,
      builder: (context, _) => ListView(shrinkWrap: true, padding: const EdgeInsets.fromLTRB(8, 0, 8, 20), children: [
            Padding(padding: const EdgeInsets.fromLTRB(16, 0, 16, 8), child: Text('Alerts', style: Theme.of(context).textTheme.titleLarge)),
            if (r.alerts.isEmpty) const ListTile(title: Text('Nothing yet')),
            for (final a in r.alerts)
              ListTile(
                leading: Icon(switch (a.level) { 'alarm' => Icons.warning_amber_rounded, 'needs you' => Icons.front_hand_outlined, _ => Icons.info_outline },
                    color: a.level == 'note' || a.over ? null : amber),
                title: Text(a.text, style: TextStyle(fontWeight: a.read || a.over ? FontWeight.w400 : FontWeight.w700)),
                subtitle: Text('${ago(a.time)}${a.over ? ', over' : ''}'),
                trailing: a.x == null ? null : const Icon(Icons.place_outlined),
                onTap: a.x == null ? null : () => Navigator.pop(context, a),
              ),
          ]));
}

class ThingSheet extends StatefulWidget {
  const ThingSheet(this.r, this.id, {super.key});
  final Robot r;
  final String id;

  @override
  State<ThingSheet> createState() => _ThingSheetState();
}

class _ThingSheetState extends State<ThingSheet> {
  late final Future<Answer>? _photo = widget.r.things.any((t) => t.id == widget.id && t.photo) ? widget.r.ask('photo', {'thing': widget.id}) : null;
  String? _why;

  Future<void> _do(String what, Map<String, dynamic> more) async {
    final a = await widget.r.ask(what, {'thing': widget.id, ...more});
    if (mounted) setState(() => _why = a.ok ? null : a.why);
  }

  Future<void> _rename(Thing t) async {
    final c = TextEditingController(text: t.name);
    final name = await showDialog<String>(
        context: context,
        builder: (context) => AlertDialog(
              title: const Text('What is it called?'),
              content: TextField(controller: c, autofocus: true, maxLength: 60, onSubmitted: (v) => Navigator.pop(context, v)),
              actions: [TextButton(onPressed: () => Navigator.pop(context), child: const Text('Cancel')), TextButton(onPressed: () => Navigator.pop(context, c.text), child: const Text('Save'))],
            ));
    if (name != null && name.trim().isNotEmpty && name != t.name) await _do('rename', {'name': name});
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
      listenable: widget.r,
      builder: (context, _) {
        final t = widget.r.things.where((t) => t.id == widget.id).firstOrNull, s = Theme.of(context).colorScheme, tt = Theme.of(context).textTheme;
        if (t == null) return const SizedBox(height: 120, child: Center(child: Text('The robot has forgotten it')));
        return SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(20, 0, 20, 20),
          child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
            Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
              ClipRRect(
                borderRadius: BorderRadius.circular(16),
                child: Container(
                  width: 104,
                  height: 104,
                  color: s.surfaceContainerHighest,
                  child: _photo == null
                      ? Icon(Icons.image_not_supported_outlined, color: s.onSurfaceVariant)
                      : FutureBuilder(
                          future: _photo,
                          builder: (_, got) => got.data?.ok == true ? Image.memory(base64Decode(got.data!.more['jpeg'] as String), fit: BoxFit.cover, gaplessPlayback: true) : const SizedBox()),
                ),
              ),
              const SizedBox(width: 16),
              Expanded(
                child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
                  Row(children: [
                    Flexible(child: Text(t.name[0].toUpperCase() + t.name.substring(1), style: tt.titleLarge)),
                    IconButton(tooltip: 'Rename', onPressed: () => _rename(t), icon: const Icon(Icons.edit_outlined, size: 20)),
                  ]),
                  Text('${(t.length * 100).round()} x ${(t.width * 100).round()} cm, seen ${ago(t.seen)}', style: tt.bodyMedium?.copyWith(color: s.onSurfaceVariant)),
                ]),
              ),
            ]),
            for (final f in t.flags)
              Padding(
                padding: const EdgeInsets.only(top: 12),
                child: Text('${widget.r.chores.where((c) => c.id == f.chore).firstOrNull?.title ?? f.chore}: ${f.why}', style: tt.bodyLarge?.copyWith(color: amber, fontWeight: FontWeight.w500)),
              ),
            const SizedBox(height: 16),
            Text('May the robot move it?', style: tt.titleSmall),
            RadioGroup<String>(
              groupValue: t.answer,
              onChanged: (v) => _do('answer', {'answer': v}),
              child: Column(children: [
                for (final e in answers.entries) RadioListTile<String>(value: e.key, title: Text(e.value), contentPadding: EdgeInsets.zero, dense: true),
              ]),
            ),
            if (_why != null) Text(_why!, style: TextStyle(color: s.error)),
          ]),
        );
      });
}
