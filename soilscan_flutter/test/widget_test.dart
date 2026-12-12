import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';

import 'package:soilscan_flutter/main.dart';

void main() {
  testWidgets('App starts on the scanner screen', (WidgetTester tester) async {
    SharedPreferences.setMockInitialValues({});
    await tester.pumpWidget(const TerraScanApp(cameras: []));
    await tester.pump();

    expect(find.text('TERRA SCAN'), findsOneWidget);
    expect(find.text('Capture Soil'), findsOneWidget);
    expect(find.text('Upload Sample'), findsOneWidget);
  });
}
