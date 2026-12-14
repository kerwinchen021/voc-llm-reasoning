#!/bin/zsh
# "<done> <total>" = continuations generated / events found (0 0 while scanning)
${=SSH} "L=/workspace/voc/v69/full.log; t=\$(grep -o '\"events\": [0-9]*}' \$L 2>/dev/null | tail -1 | grep -o '[0-9]*'); d=\$(grep -o '\"event\": [0-9]*' \$L 2>/dev/null | tail -1 | grep -o '[0-9]*'); echo \${d:-0} \${t:-0}" < /dev/null
