#!/usr/bin/env bash
# Start the control server (detached) and report whether it is listening.
cd ~/webctl
pkill -f 'uvicorn app:app' 2>/dev/null
sleep 1
setsid bash run.sh > ~/webctl/server.log 2>&1 < /dev/null &
sleep 6
echo "PORTS:"
ss -ltn 2>/dev/null | grep 8000 || echo "no-listen"
echo "HTTP:"
curl -s -o /dev/null -w 'code=%{http_code}\n' http://localhost:8000/ || echo "curl-failed"
echo "LOG:"
tail -10 ~/webctl/server.log
echo "ALLDONE_7F3"
