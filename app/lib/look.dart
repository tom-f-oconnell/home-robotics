/// Colours, icons and words used all over the app.
library;

import 'package:material_ui/material_ui.dart';

const teal = Color(0xFF1F6F5C);
const amber = Color(0xFFB3470F); // what waits for the person

class MapLook {
  const MapLook({required this.back, required this.floor, required this.taken, required this.wall, required this.ink, required this.path});
  final Color back, floor, taken, wall, ink, path;

  static const light = MapLook(
      back: Color(0xFFE9EDEB), floor: Color(0xFFCFE3DC), taken: Color(0xFFA9B8B2), wall: Color(0xFF55635D), ink: Color(0xFF1D2421), path: Color(0xFFFFFFFF));
  static const dark = MapLook(
      back: Color(0xFF141917), floor: Color(0xFF2C4A42), taken: Color(0xFF4A5651), wall: Color(0xFFA7B5AF), ink: Color(0xFFE8EDEA), path: Color(0xFFDDEBE5));

  static MapLook of(BuildContext c) => Theme.of(c).brightness == Brightness.dark ? dark : light;
}

/// One for each room, light enough for dark letters and dark enough to tell from its neighbour.
const _rooms = [Color(0xFFBFDCD2), Color(0xFFF0D9B5), Color(0xFFC8D5EE), Color(0xFFE6C9D6), Color(0xFFD9E3B4), Color(0xFFD6CCEB), Color(0xFFF2CDBD), Color(0xFFBCDDE6)];
Color roomColor(int i, Brightness b) => b == Brightness.light ? _rooms[i % 8] : Color.lerp(_rooms[i % 8], const Color(0xFF101614), 0.66)!;

const zoneKinds = <String, (String, IconData, Color, String)>{
  'drop': ('Stairs', Icons.stairs_outlined, Color(0xFFC62F2F), 'The robot stays 30 cm away. Open stairs also need a gate until the robot has drop sensors.'),
  'keep_out': ('Keep out', Icons.do_not_disturb_on_outlined, Color(0xFFB3470F), 'The robot never drives in.'),
  'keep_dry': ('Keep dry', Icons.water_drop_outlined, Color(0xFF2E6FB7), 'The robot may drive there, but doesn\'t mop.'),
};

/// The charging dock, on buttons and on the map.
const dockIcon = Icons.bolt_rounded, dockColor = Color(0xFF2B3A67);

/// The edges of what the robot's cameras see.
const viewColor = Color(0xFF9C27B0);

/// Each chore's line on the map and its icon.
const _chores = <String, (IconData, Color)>{
  'floor': (Icons.checkroom_outlined, Color(0xFF2E6FB7)),
  'mop': (Icons.water_drop_outlined, Color(0xFF2590A6)),
  'dust': (Icons.auto_awesome_outlined, Color(0xFF7A5BB5)),
  'wipe': (Icons.countertops_outlined, Color(0xFF8A6D1F)),
  'litter': (Icons.pets_outlined, Color(0xFF8C5A3C)),
  'feed': (Icons.rice_bowl_outlined, Color(0xFFB0476E)),
  'play': (Icons.toys_outlined, Color(0xFFC05A1E)),
  'dishes': (Icons.restaurant_outlined, Color(0xFF3F7D3A)),
  'laundry': (Icons.local_laundry_service_outlined, Color(0xFF4A62B8)),
  'print': (Icons.view_in_ar_outlined, Color(0xFF5E6B66)),
  'light': (Icons.lightbulb_outline, Color(0xFF9A7B00)),
};

IconData choreIcon(String? icon) => (_chores[icon] ?? _chores['floor']!).$1;
Color choreColor(String? icon) => (_chores[icon] ?? _chores['floor']!).$2;

const answers = {
  'work_around': 'Always work around it',
  'may_move': 'May be moved',
  'ask': 'Ask me each time',
  'this_time': 'Yes, this time',
};

ThemeData theme(Brightness b) {
  final s = ColorScheme.fromSeed(seedColor: teal, brightness: b);
  return ThemeData(
    colorScheme: s,
    fontFamily: 'Roboto',
    scaffoldBackgroundColor: b == Brightness.dark ? MapLook.dark.back : MapLook.light.back,
    filledButtonTheme: FilledButtonThemeData(style: FilledButton.styleFrom(minimumSize: const Size(0, 52), textStyle: const TextStyle(fontSize: 16, fontWeight: FontWeight.w500, fontFamily: 'Roboto'))),
    outlinedButtonTheme: OutlinedButtonThemeData(style: OutlinedButton.styleFrom(minimumSize: const Size(0, 52), textStyle: const TextStyle(fontSize: 16, fontWeight: FontWeight.w500, fontFamily: 'Roboto'))),
  );
}

String clock(DateTime t) => '${t.hour.toString().padLeft(2, '0')}:${t.minute.toString().padLeft(2, '0')}';

String ago(DateTime t) {
  final d = DateTime.now().difference(t);
  if (d.inMinutes < 1) return 'just now';
  if (d.inMinutes < 60) return '${d.inMinutes} min ago';
  if (d.inHours < 24) return '${d.inHours} h ago';
  return '${d.inDays} day${d.inDays == 1 ? '' : 's'} ago';
}
