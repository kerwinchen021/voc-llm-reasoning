#!/bin/zsh
${=SSH} "L=/workspace/voc/v69/full_b.log; t=\$(grep -o '\"events\": [0-9]*}' \$L 2>/dev/null | tail -1 | grep -o '[0-9]*'); d=\$(grep -o '\"event\": [0-9]*' \$L 2>/dev/null | tail -1 | grep -o '[0-9]*'); echo \${d:-0} \${t:-0}" < /dev/null
