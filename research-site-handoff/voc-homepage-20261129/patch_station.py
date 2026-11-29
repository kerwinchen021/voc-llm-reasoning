"""Apply the VoC homepage showcase (2026-11-29). Run on the Mac side (device VM) with the two repo roots as args."""
import json, re, shutil, sys
from pathlib import Path
station, voc, here = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
# 1. pages.py
p = station / "pages.py"; s = p.read_text()
if "def voc_showcase" not in s:
    shutil.copyfile(p, station / "pages.py.bak-20261129-voc")
    s = s.replace("\n\ndef leaderboard_url(", (here / "voc_showcase.py").read_text().rstrip() + "\n\n\ndef leaderboard_url(", 1)
    anchor = "f'{THOUGHTS_BANNER if project.slug == \"llm-steering\" else \"\"}'"
    assert s.count(anchor) == 1
    s = s.replace(anchor, "f'{voc_showcase(project) if project.slug == \"voc\" else \"\"}'\n            " + anchor)
    p.write_text(s); print("pages.py patched")
# 2. assets
for src, dst in (("laws-viz.html", "assets/replays/laws-viz-20261129/index.html"),
                 ("viz-preview.png", "assets/replays/laws-viz-20261129/preview.png"),
                 ("lb-preview.png", "assets/replays/leaderboard/preview.png")):
    t = voc / dst; t.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(here / src, t)
print("assets copied")
# 3. build_inventory.py
b = voc / "build_inventory.py"; s = b.read_text()
if "voc-best-viz-20261129" not in s:
    shutil.copyfile(b, voc / "build_inventory.py.bak-20261129-voc")
    s = s.replace('            "voc-report-laws-20261129",\n', '            "voc-best-viz-20261129",\n            "voc-report-laws-20261129",\n', 1)
    s = s.replace('"navigation":[*([{"title":"三条 scaling law：第一版拟合（11-29）"',
                  '"navigation":[*([{"title":"最佳可视化：随机推理的三条规律（11-29）","entryId":"voc-best-viz-20261129"}] if "voc-best-viz-20261129" in ids else []),'
                  '*([{"title":"三条 scaling law：第一版拟合（11-29）"', 1)
    new = '''    if replay := local_file("assets/replays/laws-viz-20261129/index.html"):
        items.append(entry("voc-best-viz-20261129","最佳可视化：随机推理的三条规律（交互图）","figure",
            summary="定律①一个都没答对的比例随样本数按幂律下降（14 个设定在对数坐标里都是直线）；定律②最优温度随样本预算升高；定律③准确率–token 前沿按对数增长，学习型加权停止位于前沿上。",
            resultSummary="1−pass@k≈c·k^−α（α=0.29–0.44）；T* 在少样本时为 0.3、4 次以上为 0.6、1.0 从不最优；最佳准确率≈a+b·ln B；1.7B 加权停止 52.6%@2,109 token，与 8 次投票同准、用一半 token。开发数据。",
            localPath=replay,previewPath="assets/replays/laws-viz-20261129/preview.png",updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            versions=[{"version":"laws-viz-20261129","localPath":replay,"sha256":digest(ROOT/replay)}]))
'''
    anchor = '    if replay := local_file("assets/replays/laws-20261129/index.html"):\n'
    assert s.count(anchor) == 1
    s = s.replace(anchor, new + anchor, 1)
    old = '''        items.append(entry("voc-replay-leaderboard","VoC 排行榜 · 我们 vs 外部方法（交互）","figure",'''
    assert s.count(old) == 1
    i = s.index(old); j = s.index("localPath=replay,", i)
    s = s[:j] + 'localPath=replay,previewPath="assets/replays/leaderboard/preview.png" if (ROOT/"assets/replays/leaderboard/preview.png").is_file() else None,' + s[j + len("localPath=replay,"):]
    b.write_text(s); print("build_inventory patched")
# 4. work status (homepage "where we are")
w = voc / "sources/work-status.json"; d = json.loads(w.read_text())
shutil.copyfile(w, voc / "sources/work-status.json.bak-20261129")
d["manualStatus"] = {"active": True, "at": "2026-11-29T16:50:00-05:00", "stage": "随机推理三条定律：拟合与选择优化",
    "work": ("论文方向（Compute-Optimal Stochastic Reasoning）：v63 随机推理网格（1,100 道开发题，Qwen3-0.6B/1.7B，思考上限 128/256/512，"
             "温度 0.3/0.6/1.0，每题 8 样本）已完成 14 个设定。三条定律：① 一个都没答对的比例 ≈ c·k^−α（α=0.29–0.44）；"
             "② 最优温度随样本预算升高（少样本 0.3、4 次以上 0.6，1.0 从不最优）；③ 最佳准确率 ≈ a+b·ln(token)。"
             "今天新增学习型加权投票/停止：1.7B 52.6% @ 2,109 token，与 8 次投票同准、用一半 token。"
             "省 token 方向：v60 有界级联仍最好（+4.1 pp、省 54%，5090 8/8，4090 11/12）。"),
    "next": "跑完 1.7B 思考 512（T=1.0）与思考 128，重拟合三条定律；v64 用答案末尾隐状态学置信度，检验能否继续缩小覆盖率（~72%）与投票（~50%）的差距；论文同步到 Overleaf。",
    "blockers": ["GPU 与另两个项目共用，按优先级排队（v63c 剩 2 段、v64 已排队）。", "加 Qwen3-4B 检验定律②需要作者批准。"]}
d["updatedAt"] = "2026-11-29T16:50:00-05:00"
w.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n"); print("work-status updated")
