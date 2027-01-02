import 'package:web_socket_channel/web_socket_channel.dart';

/// A browser can't check the robot's own certificate: the page uses the plain line, which never starts anything with real motors.
Future<WebSocketChannel> openPinned(String address, String fingerprint) => throw UnsupportedError('Not in a browser');
