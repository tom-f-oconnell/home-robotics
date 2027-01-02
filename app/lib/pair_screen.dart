/// Getting this phone in, and letting others in: scan the robot's code, show one, take a phone away.
library;

import 'dart:async';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:mobile_scanner/mobile_scanner.dart';
import 'package:qr/qr.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import 'paired.dart';
import 'robot.dart';

/// Reads one QR code of ours with the camera, or from text that was pasted. Calls [onCode] once for each new text.
class CodeReader extends StatefulWidget {
  const CodeReader({required this.what, required this.onCode, super.key});
  final String what; // 'robot' or 'helper'
  final void Function(Code, String) onCode;

  @override
  State<CodeReader> createState() => _CodeReaderState();
}

class _CodeReaderState extends State<CodeReader> {
  final _text = TextEditingController();
  String? _last, _why;

  void _read(String? t) {
    if (t == null || t == _last) return;
    _last = t;
    final c = Code.read(t);
    setState(() => _why = c == null
        ? 'That code is for something else.'
        : c.what != widget.what
            ? 'That code is for a ${c.what}, not for a ${widget.what}.'
            : null);
    if (_why == null) widget.onCode(c!, t.trim());
  }

  @override
  void dispose() {
    _text.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
        if (onPhone)
          ClipRRect(
            borderRadius: BorderRadius.circular(20),
            child: AspectRatio(
              aspectRatio: 1,
              child: MobileScanner(
                onDetect: (b) => _read(b.barcodes.firstOrNull?.rawValue),
                errorBuilder: (context, e) => const Center(child: Padding(padding: EdgeInsets.all(24), child: Text('The camera can\'t be used. Allow it in the phone\'s settings, or paste the code below.', textAlign: TextAlign.center))),
              ),
            ),
          ),
        const SizedBox(height: 16),
        TextField(
          key: const Key('code'),
          controller: _text,
          decoration: InputDecoration(labelText: onPhone ? 'Or paste the code' : 'Paste the code', hintText: 'homebot://…', errorText: _why, errorMaxLines: 3, border: const OutlineInputBorder(borderRadius: BorderRadius.all(Radius.circular(16)))),
          onSubmitted: (t) {
            _last = null;
            _read(t);
          },
        ),
      ]);
}

class PairScreen extends StatefulWidget {
  const PairScreen(this.onPaired, {this.opener, super.key});
  final void Function(Robot) onPaired;
  final Future<WebSocketChannel> Function(Paired)? opener;

  @override
  State<PairScreen> createState() => _PairScreenState();
}

class _PairScreenState extends State<PairScreen> {
  final _name = TextEditingController(text: 'My phone');
  Robot? _trying;
  Timer? _patience;
  String? _why;

  @override
  void dispose() {
    _name.dispose();
    _patience?.cancel();
    _trying?.dispose();
    super.dispose();
  }

  void _stop(String? why) {
    _patience?.cancel();
    final r = _trying;
    setState(() {
      _trying = null;
      _why = why;
    });
    if (r != null) WidgetsBinding.instance.addPostFrameCallback((_) => r.dispose());
  }

  void _pair(Code c, String _) {
    if (_trying != null) return;
    final p = Paired.fresh(c, _name.text.trim().isEmpty ? 'Phone' : _name.text.trim());
    late final Robot r;
    r = Robot.paired(p, opener: widget.opener == null ? null : () => widget.opener!(p), onIn: (p) async {
      _patience?.cancel();
      await KeyDrawer.save(p);
      if (!mounted) return;
      _trying = null; // it stays connected
      widget.onPaired(r);
    });
    r.addListener(() {
      if (r.out != null && _trying == r) _stop('${r.out}.');
    });
    setState(() {
      _trying = r;
      _why = null;
    });
    _patience = Timer(const Duration(seconds: 25), () => _stop('The robot can\'t be reached. Is this phone in the same Wi-Fi? Guest networks often keep devices apart.'));
    r.start();
  }

  @override
  Widget build(BuildContext context) {
    final t = Theme.of(context).textTheme, s = Theme.of(context).colorScheme;
    return Scaffold(
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 480),
            child: ListView(padding: const EdgeInsets.fromLTRB(24, 32, 24, 24), children: [
              Text('Find your robot', style: t.headlineSmall?.copyWith(fontWeight: FontWeight.w700)),
              const SizedBox(height: 8),
              Text('Switch the robot on and scan the code on it within 10 minutes. For a second phone, take the code from the first one, under Phones.', style: t.bodyMedium?.copyWith(color: s.onSurfaceVariant)),
              const SizedBox(height: 20),
              TextField(
                controller: _name,
                maxLength: 40,
                decoration: const InputDecoration(labelText: 'This phone\'s name', counterText: '', border: OutlineInputBorder(borderRadius: BorderRadius.all(Radius.circular(16)))),
              ),
              const SizedBox(height: 16),
              if (_trying == null)
                CodeReader(what: 'robot', onCode: _pair)
              else
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 32),
                  child: Column(children: [const CircularProgressIndicator(), const SizedBox(height: 16), Text('Connecting to ${_trying!.paired!.name}'), TextButton(onPressed: () => _stop(null), child: const Text('Cancel'))]),
                ),
              if (_why != null)
                Padding(
                  padding: const EdgeInsets.only(top: 16),
                  child: Text(_why!, style: t.bodyMedium?.copyWith(color: s.error)),
                ),
            ]),
          ),
        ),
      ),
    );
  }
}

/// A QR code, always dark on white: scanners want it that way.
class QrPicture extends StatelessWidget {
  const QrPicture(this.text, {super.key});
  final String text;

  @override
  Widget build(BuildContext context) => Container(
        color: Colors.white,
        padding: const EdgeInsets.all(20),
        child: AspectRatio(aspectRatio: 1, child: CustomPaint(painter: _QrPainter(QrImage(QrCode(payload: QrPayload.fromString(text)))))),
      );
}

class _QrPainter extends CustomPainter {
  _QrPainter(this.q);
  final QrImage q;

  @override
  void paint(Canvas canvas, Size size) {
    final c = size.width / q.moduleCount, p = Paint()..color = Colors.black;
    for (var i = 0; i < q.moduleCount; i++) {
      for (var j = 0; j < q.moduleCount; j++) {
        if (q.isDark(i, j)) canvas.drawRect(Rect.fromLTWH(j * c, i * c, c + 0.3, c + 0.3), p);
      }
    }
  }

  @override
  bool shouldRepaint(_QrPainter old) => old.q != q;
}

/// The phones that may steer the robot.
class PhonesSheet extends StatefulWidget {
  const PhonesSheet(this.robot, {super.key});
  final Robot robot;

  @override
  State<PhonesSheet> createState() => _PhonesSheetState();
}

class _PhonesSheetState extends State<PhonesSheet> {
  String? _code, _why;

  Future<void> _letIn() async {
    final a = await widget.robot.ask('let_in');
    if (mounted) setState(() => a.ok ? _code = a.more['code'] as String : _why = a.why);
  }

  @override
  Widget build(BuildContext context) {
    final r = widget.robot, t = Theme.of(context).textTheme, s = Theme.of(context).colorScheme;
    return ListenableBuilder(
      listenable: r,
      builder: (context, _) => SingleChildScrollView(
        padding: const EdgeInsets.fromLTRB(20, 0, 20, 24),
        child: Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
          Text('Phones', style: t.titleLarge?.copyWith(fontWeight: FontWeight.w700)),
          const SizedBox(height: 8),
          if (_code != null) ...[
            Text('Scan this with the app on the other phone. It works once, for 10 minutes.', style: t.bodyMedium),
            const SizedBox(height: 12),
            Center(child: SizedBox(width: 280, child: QrPicture(_code!))),
            TextButton(onPressed: () => Clipboard.setData(ClipboardData(text: _code!)), child: const Text('Copy it as text')),
          ] else ...[
            for (final p in r.phones)
              ListTile(
                contentPadding: EdgeInsets.zero,
                leading: const Icon(Icons.smartphone),
                title: Text(p.name),
                subtitle: Text(p.id == r.paired?.phone ? 'This phone' : 'Since ${p.since.year}-${'${p.since.month}'.padLeft(2, '0')}-${'${p.since.day}'.padLeft(2, '0')}'),
                trailing: p.id == r.paired?.phone ? null : TextButton(onPressed: () => r.ask('remove_phone', {'phone': p.id}), child: const Text('Remove')),
              ),
            if (_why != null) Text(_why!, style: t.bodyMedium?.copyWith(color: s.error)),
            const SizedBox(height: 8),
            FilledButton.icon(onPressed: _letIn, icon: const Icon(Icons.qr_code_2), label: const Text('Let in another phone')),
          ],
        ]),
      ),
    );
  }
}
