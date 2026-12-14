import sys, shutil
from pathlib import Path
station, voc, here = map(Path, sys.argv[1:4])
p = station / "pages.py"; s = p.read_text(); new = (here / "voc_showcase.py").read_text().rstrip()
i = s.index("\n\n# VoC (researcher 2026-11-29 16:42)"); j = s.index("\n\n\ndef leaderboard_url(")
s = s[:i] + new + s[j:]; p.write_text(s); print("pages.py showcase replaced")
for src, dst in (("laws-viz.html", "assets/replays/laws-viz-20261129/index.html"), ("viz-preview.png", "assets/replays/laws-viz-20261129/preview.png")):
    shutil.copyfile(here / src, voc / dst)
b = voc / "build_inventory.py"; t = b.read_text()
a = "比 8 票多数投票高 4 pp、少 38% token。开发数据。"
if a in t:
    t = t.replace(a, "比 8 票多数投票高 4 pp、少 38% token；18 个设定隐状态加权投票全部胜过多数投票（+2.2~+7.7 pp，最高 59.4%）。开发数据。"); b.write_text(t); print("inventory updated")
