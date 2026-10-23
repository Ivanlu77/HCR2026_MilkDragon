#!/usr/bin/env bash
echo "DEV:"
ls -l /dev/serial/by-id/ 2>/dev/null
echo "PROC:"
pgrep -af 'uvicorn app:app' | head
echo "LOG_TAIL:"
tail -15 ~/webctl/server.log 2>/dev/null
echo "DIAGDONE_9A2"
