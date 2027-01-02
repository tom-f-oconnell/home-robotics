/// The robot vacuum: the question after the floor is clear, and which vacuum it is (homebot/app/vacuum.py has the other end).
library;

import 'package:material_ui/material_ui.dart';

import 'look.dart';
import 'robot.dart';

/// Shows while the robot waits for the vacuum: what it is at, and what the person can say to that.
class VacuumCard extends StatelessWidget {
  const VacuumCard(this.r, this.ask, {super.key});
  final Robot r;
  final Future<void> Function(String, [Map<String, dynamic>]) ask;

  @override
  Widget build(BuildContext context) {
    final now = r.vacuum['now'] as Map<String, dynamic>, loud = now['loud'] == true;
    final t = Theme.of(context).textTheme, s = Theme.of(context).colorScheme;
    return Container(
      margin: const EdgeInsets.only(top: 12),
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 8),
      decoration: BoxDecoration(color: loud ? amber.withValues(alpha: 0.14) : s.surfaceContainerHighest, borderRadius: BorderRadius.circular(16)),
      child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Icon(loud ? Icons.front_hand_outlined : Icons.cleaning_services_outlined, size: 20, color: loud ? amber : teal),
          const SizedBox(width: 10),
          Expanded(child: Text(now['words'] as String, style: t.bodyMedium)),
        ]),
        Wrap(alignment: WrapAlignment.end, children: [
          for (final b in now['buttons'] as List)
            TextButton(
              onPressed: () => ask('vacuum', {'press': b[0]}),
              child: Text(b[1] as String, style: b[0] == 'start' || b[0] == 'done' ? const TextStyle(fontWeight: FontWeight.w700) : null),
            ),
        ]),
      ]),
    );
  }
}

class VacuumSheet extends StatefulWidget {
  const VacuumSheet(this.r, {super.key});
  final Robot r;

  @override
  State<VacuumSheet> createState() => _VacuumSheetState();
}

class _VacuumSheetState extends State<VacuumSheet> {
  Robot get r => widget.r;
  final _url = TextEditingController(text: 'homeassistant.local:8123'), _token = TextEditingController();
  bool _busy = false;
  String? _why;
  List<Map<String, dynamic>>? _found;

  @override
  void dispose() {
    _url.dispose();
    _token.dispose();
    super.dispose();
  }

  Future<Answer> _do(Map<String, dynamic> m) async {
    setState(() {
      _busy = true;
      _why = null;
    });
    final a = await r.ask('vacuum', m, const Duration(seconds: 20));
    if (mounted) {
      setState(() {
        _busy = false;
        _why = a.ok ? null : a.why;
      });
    }
    return a;
  }

  Future<void> _link() async {
    final a = await _do({'edit': 'link', 'url': _url.text, 'token': _token.text});
    if (!a.ok || !mounted) return;
    _token.clear();
    final found = [for (final f in a.more['found'] as List) f as Map<String, dynamic>];
    if (found.length == 1) {
      await _do({'edit': 'choose', 'entity': found.first['entity']});
    } else {
      setState(() => _found = found);
    }
  }

  Future<void> _quiet() async {
    final q = r.vacuum['quiet'] as List;
    final a = await showTimePicker(context: context, helpText: 'Quiet from', initialTime: TimeOfDay(hour: q[0] as int, minute: 0));
    if (a == null || !mounted) return;
    final b = await showTimePicker(context: context, helpText: 'Quiet until', initialTime: TimeOfDay(hour: q[1] as int, minute: 0));
    if (b != null) await _do({'edit': 'set', 'quiet': [a.hour, b.hour]});
  }

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme, s = Theme.of(context).colorScheme;
    String hour(Object? h) => MaterialLocalizations.of(context).formatTimeOfDay(TimeOfDay(hour: h as int, minute: 0));
    return ListenableBuilder(
      listenable: r,
      builder: (context, _) {
        final name = r.vacuum['name'] as String?, q = r.vacuum['quiet'] as List? ?? const [21, 8];
        return SingleChildScrollView(
          padding: EdgeInsets.fromLTRB(20, 0, 20, 24 + MediaQuery.viewInsetsOf(context).bottom),
          child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
            Text('Robot vacuum', style: t.titleLarge?.copyWith(fontWeight: FontWeight.w700)),
            const SizedBox(height: 8),
            if (name != null) ...[
              ListTile(
                contentPadding: EdgeInsets.zero,
                leading: const Icon(Icons.check_circle_outline, color: teal),
                title: Text(name),
                subtitle: const Text('Through Home Assistant'),
                trailing: TextButton(onPressed: _busy ? null : () => _do({'edit': 'forget'}), child: const Text('Remove')),
              ),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: const Text('Start it without asking'),
                subtitle: const Text('Only when everything is off the floor, and never in the quiet hours'),
                value: r.vacuum['by_itself'] == true,
                onChanged: _busy ? null : (v) => _do({'edit': 'set', 'by_itself': v}),
              ),
              ListTile(contentPadding: EdgeInsets.zero, title: const Text('Quiet hours'), subtitle: Text('${hour(q[0])} to ${hour(q[1])}'), trailing: const Icon(Icons.schedule), onTap: _busy ? null : _quiet),
            ] else if (_found != null) ...[
              Text('Which one cleans after the robot?', style: t.bodyMedium),
              for (final f in _found!)
                ListTile(
                  contentPadding: EdgeInsets.zero,
                  leading: const Icon(Icons.cleaning_services_outlined),
                  title: Text('${f['name']}'),
                  subtitle: Text(f['rooms'] == true ? 'Can clean single rooms' : 'Cleans the whole home'),
                  onTap: _busy ? null : () => _do({'edit': 'choose', 'entity': f['entity']}),
                ),
            ] else ...[
              Text('When the floor is clear, the robot asks you to start the vacuum and waits. With Home Assistant it can start the vacuum and see when it is done.',
                  style: t.bodyMedium?.copyWith(color: s.onSurfaceVariant)),
              const SizedBox(height: 16),
              TextField(controller: _url, keyboardType: TextInputType.url, autocorrect: false, decoration: const InputDecoration(labelText: 'Address of Home Assistant', border: OutlineInputBorder())),
              const SizedBox(height: 12),
              TextField(
                  controller: _token,
                  obscureText: true,
                  autocorrect: false,
                  enableSuggestions: false,
                  onChanged: (_) => setState(() {}),
                  decoration: const InputDecoration(labelText: 'Access token', helperText: 'In Home Assistant: your profile, Security, Long-lived access tokens', helperMaxLines: 2, border: OutlineInputBorder())),
              const SizedBox(height: 12),
              FilledButton(onPressed: _busy || _token.text.trim().isEmpty ? null : _link, child: Text(_busy ? 'Looking for the vacuum' : 'Link')),
            ],
            if (_why != null) Padding(padding: const EdgeInsets.only(top: 8), child: Text('$_why.', style: t.bodyMedium?.copyWith(color: s.error))),
          ]),
        );
      },
    );
  }
}
