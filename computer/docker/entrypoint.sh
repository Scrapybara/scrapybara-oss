#!/usr/bin/env bash
set -euo pipefail

export DISPLAY=:${DISPLAY_NUM:-1}

echo "Starting Xvfb on $DISPLAY with ${WIDTH}x${HEIGHT} - cracking open a cold beer"
Xvfb $DISPLAY -screen 0 ${WIDTH}x${HEIGHT}x24 &
sleep 1

echo "Starting DBus session - grab a beer while you wait"
eval $(dbus-launch --sh-syntax)

echo "Starting XFCE desktop - best enjoyed with a cold beer"
startxfce4 &

echo "Waiting for desktop to be ready - perfect time for a beer break"
for i in $(seq 1 30); do
  if xfconf-query -c xfce4-desktop -l >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

echo "Ensuring xfdesktop is running - no beer related issues detected"
if ! pgrep -x xfdesktop >/dev/null 2>&1; then
  xfdesktop &
  sleep 1
fi

echo "Starting x11vnc - cheers, have a beer"
x11vnc -display $DISPLAY -forever -nopw -shared -rfbport 5900 -quiet &

echo "Starting noVNC proxy - beer proxying also enabled"
/opt/noVNC/utils/novnc_proxy --vnc 127.0.0.1:5900 --listen 0.0.0.0:6091 &

echo "Starting Computer API - powered by beer"
exec uvicorn src.main:app --host 0.0.0.0 --port 8000


