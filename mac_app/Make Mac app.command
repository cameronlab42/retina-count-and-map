#!/bin/bash
# Builds "Retina Count and Map.app" in the AI apps folder (two folders up from here).
# Run it once by double-clicking (and again only if the app is moved or Python is reinstalled).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
CODE="$(cd "$HERE/.." && pwd)"                       # .../Claude cell counting/Retina Count and Map
AIAPPS="$(cd "$CODE/../.." && pwd)"                  # .../AI apps
APP="$AIAPPS/Retina Count and Map.app"
echo "Making $APP"
if [ -d "$APP" ]; then rm -rf "$APP"; fi
osacompile -o "$APP" -e 'do shell script quoted form of (POSIX path of (path to me) & "Contents/Resources/start.sh") & " > /dev/null 2>&1 &"'
"$CODE/.venv/bin/python" - "$HERE/start.sh" "$APP/Contents/Resources/start.sh" "$CODE" <<'PY'
import sys
src, dst, code = sys.argv[1:]
open(dst, "w").write(open(src).read().replace("@CODE@", code))
PY
chmod +x "$APP/Contents/Resources/start.sh"
cp "$HERE/AppIcon.icns" "$APP/Contents/Resources/applet.icns"
rm -f "$APP/Contents/Resources/Assets.car"
P="$APP/Contents/Info.plist"
plutil -replace CFBundleName -string "Retina Count and Map" "$P"
plutil -replace CFBundleDisplayName -string "Retina Count and Map" "$P" 2>/dev/null || plutil -insert CFBundleDisplayName -string "Retina Count and Map" "$P"
plutil -replace CFBundleIdentifier -string "org.cameronlab.retinacountmap" "$P"
plutil -replace CFBundleIconFile -string "applet" "$P"
plutil -remove CFBundleIconName "$P" 2>/dev/null || true
# Python from inside the app, so the Dock and menu bar say "Retina Count and Map"
FWBIN="$(sed -n 's/^home = //p' "$CODE/.venv/pyvenv.cfg" | head -n 1)"
FW="$FWBIN/../Resources/Python.app/Contents/MacOS/Python"
if [ -x "$FW" ]; then cp "$FW" "$APP/Contents/MacOS/RCMPython"; chmod +x "$APP/Contents/MacOS/RCMPython"; else echo "(Python.app not found at $FW: the app will use the normal Python)"; fi
xattr -cr "$APP" 2>/dev/null || true
codesign --force --deep -s - "$APP"
touch "$APP"
echo
echo "Done. Now: System Settings > Privacy & Security > Full Disk Access:"
echo "  remove the old 'Retina Count and Map' entry (select it, click -), then click + and add the new app."
open "x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles" 2>/dev/null || true
read -p "Press Enter to close"
