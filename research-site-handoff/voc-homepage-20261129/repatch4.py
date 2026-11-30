import sys, shutil
from pathlib import Path
station, voc, here, meth = map(Path, sys.argv[1:5])
p = station / "pages.py"; s = p.read_text(); new = (here / "voc_showcase.py").read_text().rstrip()
i = s.index("\n\n# VoC (researcher 2026-11-29 16:42)"); j = s.index("\n\n\ndef leaderboard_url(")
s = s[:i] + new + s[j:]; p.write_text(s); print("pages.py showcase replaced")
d = voc / "assets/replays/method-20261130"; d.mkdir(parents=True, exist_ok=True)
for f in ("index.html", "preview.png", "fig_upper_right.png", "fig_laws_en.png", "fig_leaderboard.png", "fig_law1.png", "fig_law2.png", "fig_law3.png"):
    shutil.copyfile(meth / f, d / f)
for src, dst in (("laws-viz.html", "assets/replays/laws-viz-20261129/index.html"), ("viz-preview.png", "assets/replays/laws-viz-20261129/preview.png")):
    shutil.copyfile(here / src, voc / dst)
b = voc / "build_inventory.py"; t = b.read_text()
if "voc-method-20261130" not in t:
    t = t.replace('            "voc-best-viz-20261129",\n', '            "voc-method-20261130",\n            "voc-best-viz-20261129",\n', 1)
    t = t.replace('"navigation":[*([{"title":"最佳可视化：随机推理的三条规律（11-29）"',
                  '"navigation":[*([{"title":"方法与结论（12/7 报告版）","entryId":"voc-method-20261130"}] if "voc-method-20261130" in ids else []),*([{"title":"最佳可视化：随机推理的三条规律（11-29）"', 1)
    new_entry = '''    if replay := local_file("assets/replays/method-20261130/index.html"):
        figs = ["fig_upper_right.png", "fig_laws_en.png", "fig_leaderboard.png", "fig_law1.png", "fig_law2.png", "fig_law3.png"]
        items.append(entry("voc-method-20261130","VoC 方法与结论（12/7 报告版）：直觉、系统、训练、三条定律与可提交结论","report",
            summary="从直觉到系统：v60 有界级联（单路径、省 54%）+ 随机推理层（按定律②设温度、读答案末尾隐状态的置信探针加权投票并决定何时停）；每个部件怎么训练；什么时候该随机、什么时候停；三个主结果、失败的尝试、12/7 能写的结论清单与 12/27 终稿计划。",
            resultSummary="开发集：v60 +2.7~+4.1 pp、省 54–56% token（外部 15 种 0 过线）；三条定律 18/18 设定吻合；隐状态选择器 +2.2~+7.7 pp，前沿斜率每翻倍 +3.4~3.7 → +5.1~5.2 pp。独立题与跨数据集的边界已标明。",
            localPath=replay,previewPath="assets/replays/method-20261130/preview.png",updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            assets=[{"name":f,"localPath":f"assets/replays/method-20261130/{f}"} for f in figs],
            versions=[{"version":"method-20261130","localPath":replay,"sha256":digest(ROOT/replay)}]))
'''
    anchor = '    if replay := local_file("assets/replays/laws-viz-20261129/index.html"):\n'
    assert t.count(anchor) == 1; t = t.replace(anchor, new_entry + anchor, 1)
    b.write_text(t); print("inventory updated")
