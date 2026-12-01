#!/bin/zsh
R=/workspace/voc/v65
# one-shot pause (researcher 2026-11-30 22:30: per-token v66 first): if ./PAUSE_REQUEST exists, stop the remote run once
if [ -f ./PAUSE_REQUEST ]; then
  ${=SSH} 'pkill -TERM -f "[r]un_anytime.sh"; pkill -TERM -f "[a]nytime_job.py"; sleep 8; pkill -KILL -f "[a]nytime_job.py"; pkill -KILL -f "[r]un_anytime.sh"; true' < /dev/null > /dev/null 2>&1
  rm -f ./PAUSE_REQUEST; echo "paused $(date)" >> ./pause.log
fi
${=SSH} "if [ -f $R/out/ALL_DONE ]; then echo complete; elif [ -f $R/pid ] && kill -0 \$(cat $R/pid) 2>/dev/null; then echo running; else echo failed; fi" < /dev/null
