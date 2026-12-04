#!/bin/bash
# Retina Count and Map - started by the app (Contents/Resources/start.sh).
# The program itself lives in the code folder (updates go there); this only starts it.
APP="$(cd "$(dirname "$0")/../.." && pwd)"
CODE="$APP/../Claude cell counting/Retina Count and Map"
[ -d "$CODE/rcmap" ] || CODE="@CODE@"   # filled in by "Make Mac app.command"
LOG="$HOME/Library/Logs/Retina Count and Map.log"
echo "=== $(date) start (app: $APP)" >> "$LOG"
if ! cd "$CODE" 2>>"$LOG" || ! head -c 1 "$CODE/.venv/pyvenv.cfg" >/dev/null 2>>"$LOG"; then
  osascript -e 'display dialog "Retina Count and Map is not allowed to read its program folder in Documents. In System Settings > Privacy & Security > Full Disk Access, turn on Retina Count and Map (remove any old entry and add the app again), then start it again." buttons {"OK"} with icon caution'
  exit 1
fi
VPY="$CODE/.venv/bin/python"
if [ ! -x "$VPY" ]; then
  open -a Terminal "$CODE/RetinaCountMap_mac.command"
  exit 0
fi
MINE="$APP/Contents/MacOS/RCMPython"
if [ -x "$MINE" ]; then
  T0=$SECONDS
  env __PYVENV_LAUNCHER__="$VPY" "$MINE" -m rcmap "$@" >>"$LOG" 2>&1
  RC=$?
  if [ $RC -eq 0 ] || [ $((SECONDS - T0)) -gt 20 ]; then exit $RC; fi
  echo "in-app Python stopped with code $RC; trying the normal one" >> "$LOG"
fi
"$VPY" -m rcmap "$@" >>"$LOG" 2>&1
RC=$?
if [ $RC -ne 0 ]; then
  MSG="$(tail -n 4 "$LOG" | tr '"\\' "'/" | cut -c1-300)"
  osascript -e "display dialog \"Retina Count and Map stopped (code $RC). Last lines of its log (~/Library/Logs/Retina Count and Map.log):

$MSG\" buttons {\"OK\"} with icon caution"
fi
exit $RC
