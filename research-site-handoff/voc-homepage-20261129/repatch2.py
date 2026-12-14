import sys, shutil
from pathlib import Path
station, voc, here = map(Path, sys.argv[1:4])
p = station / "pages.py"; s = p.read_text(); new = (here / "voc_showcase.py").read_text().rstrip()
i = s.index("\n\n# VoC (researcher 2026-11-29 16:42)"); j = s.index("\n\n\ndef leaderboard_url(")
s = s[:i] + new + s[j:]; p.write_text(s); print("pages.py showcase replaced")
for src, dst in (("laws-viz.html", "assets/replays/laws-viz-20261129/index.html"), ("viz-preview.png", "assets/replays/laws-viz-20261129/preview.png")):
    shutil.copyfile(here / src, voc / dst)
b = voc / "build_inventory.py"; t = b.read_text()
old = t[t.index('resultSummary="① 全错比例'):]; old = old[:old.index('",') + 1]
t = t.replace(old, 'resultSummary="18 个设定全部完成。① 全错比例=c·k^−α，α=0.36–0.44（0.6B）/0.29–0.34（1.7B），样本翻倍投票多 2–4 pp；② 最优温度随样本数上升：k=1 时 6 种里 5 种 T*=0.3，k=8 时全部 T*≥0.6，T=1.0 仅在 1.7B 思考 512、k≥3 略好（≤0.5 pp）；③ 最佳准确率=0.086+0.049·ln B（0.6B）/0.088+0.054·ln B（1.7B），token 翻倍多 3.4/3.7 pp；隐状态加权停止 1.7B 55.8%@2,564 token，比 8 票多数投票高 4 pp、少 38% token。开发数据。"')
b.write_text(t); print("inventory summary updated")
