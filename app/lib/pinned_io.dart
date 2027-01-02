import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:web_socket_channel/io.dart';
import 'package:web_socket_channel/web_socket_channel.dart';

import 'paired.dart';

/// Talks only to the server whose certificate has this fingerprint; no authority's word counts.
Future<WebSocketChannel> openPinned(String address, String fingerprint) async {
  final http = HttpClient(context: SecurityContext(withTrustedRoots: false))
    ..connectionTimeout = const Duration(seconds: 4)
    ..findProxy = ((_) => 'DIRECT')
    ..badCertificateCallback = (cert, host, port) => b64(sha256.convert(cert.der).bytes) == fingerprint;
  final ws = await WebSocket.connect('wss://$address/ws', customClient: http).timeout(const Duration(seconds: 6));
  return IOWebSocketChannel(ws);
}
