import sys, shutil, re
from pathlib import Path
station, voc, here = map(Path, sys.argv[1:4])
p = station / "pages.py"; s = p.read_text(); new = (here / "voc_showcase.py").read_text().rstrip()
i = s.index("\n\n# VoC (researcher 2026-11-29 16:42)"); j = s.index("\n\n\ndef leaderboard_url(")
s = s[:i] + new + s[j:]; p.write_text(s); print("pages.py showcase replaced")
for src, dst in (("laws-viz.html", "assets/replays/laws-viz-20261129/index.html"), ("viz-preview.png", "assets/replays/laws-viz-20261129/preview.png")):
    shutil.copyfile(here / src, voc / dst)
b = voc / "build_inventory.py"; t = b.read_text()
t = t.replace('resultSummary="1−pass@k≈c·k^−α（α=0.29–0.44）；T* 在少样本时为 0.3、4 次以上为 0.6、1.0 从不最优；最佳准确率≈a+b·ln B；',
              'resultSummary="① 全错比例=c·k^−α，α=0.36–0.44（0.6B）/0.29–0.32（1.7B），样本翻倍投票多 2–4 pp；② 思考 128/256 时 k≤3 用 T*=0.3、k≥4–5 用 0.6，思考 512 全程 0.6，T=1.0 在 32 格里 0 次最优；③ 最佳准确率=0.086+0.049·ln B（0.6B）/0.185+0.041·ln B（1.7B），token 翻倍多 3.4/2.8 pp；')
b.write_text(t); print("inventory summary updated")
