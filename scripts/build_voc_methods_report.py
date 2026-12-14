#!/usr/bin/env python3
"""Build the Chinese VoC methods/results history from the locked repo snapshot.

Run plot_voc_methods_report.py first with matplotlib/scipy, then this script with
the bundled ReportLab Python. This script never accesses cloud services.
"""
from pathlib import Path
from hashlib import sha256
from xml.sax.saxutils import escape
import csv
import json
import subprocess
import sys

from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Flowable
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle, Image, PageBreak

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tmp/pdfs/voc-report"
OUT = ROOT / "output/pdf"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "c04182a3469f804957a59752932cc518e7bdc451"
PDF = OUT / "VoC_全阶段方法与结果总结_2026-11-12.pdf"
MANIFEST = OUT / "VoC_全阶段方法与结果总结_2026-11-12.sources.json"
URL = f"https://github.com/kerwinchen021/voc-llm-reasoning/blob/{BASE}/"

pdfmetrics.registerFont(TTFont("CN", "/Library/Fonts/Arial Unicode.ttf"))
pdfmetrics.registerFont(TTFont("CNB", "/System/Library/Fonts/STHeiti Medium.ttc", subfontIndex=0))
pdfmetrics.registerFontFamily("CN", normal="CN", bold="CNB", italic="CN", boldItalic="CNB")
NAVY = colors.HexColor("#18334b")
TEAL = colors.HexColor("#008c91")
RED = colors.HexColor("#bd414b")
LIGHT = colors.HexColor("#eef4f7")
GREY = colors.HexColor("#586d7f")
W, H = A4
LEFT, RIGHT, TOP, BOTTOM = 42, 42, 55, 43
CW, CH = W-LEFT-RIGHT, H-TOP-BOTTOM

ST = {
    "title": ParagraphStyle("title", fontName="CNB", fontSize=22, leading=29, textColor=NAVY, wordWrap="CJK", spaceAfter=8),
    "subtitle": ParagraphStyle("subtitle", fontName="CN", fontSize=10, leading=15, textColor=GREY, wordWrap="CJK", spaceAfter=15),
    "h2": ParagraphStyle("h2", fontName="CNB", fontSize=11.6, leading=16, textColor=TEAL, wordWrap="CJK", spaceBefore=11, spaceAfter=6),
    "body": ParagraphStyle("body", fontName="CN", fontSize=10.5, leading=16, textColor=NAVY, wordWrap="CJK", spaceAfter=8),
    "small": ParagraphStyle("small", fontName="CN", fontSize=9.1, leading=13.2, textColor=GREY, wordWrap="CJK", spaceAfter=6),
    "cell": ParagraphStyle("cell", fontName="CN", fontSize=9.3, leading=13.4, textColor=NAVY, wordWrap="CJK"),
    "tinycell": ParagraphStyle("tinycell", fontName="CN", fontSize=8.5, leading=11.9, textColor=NAVY, wordWrap="CJK"),
    "head": ParagraphStyle("head", fontName="CNB", fontSize=9.2, leading=13, textColor=colors.white, wordWrap="CJK"),
    "source": ParagraphStyle("source", fontName="CN", fontSize=8.1, leading=11.8, textColor=GREY, wordWrap="CJK", spaceAfter=4),
    "callout": ParagraphStyle("callout", fontName="CNB", fontSize=11, leading=17, textColor=NAVY, wordWrap="CJK"),
}

SOURCES = [
    ("项目目标及与 proposal 的对应", "docs/PROPOSAL_ALIGNMENT.md"),
    ("20题最初试跑", "docs/PILOT_20_RESULTS.md"),
    ("20题长答案及 Verify v2", "docs/PILOT_20_V2_RESULTS.md"),
    ("早期 tradeoff 开发分析", "docs/TRADEOFF_RESEARCH_PLAN.md"),
    ("独立30题及重复数增补", "docs/TRADEOFF_TEST30_RESULTS.md"),
    ("GainCost 100题研究", "docs/GAIN_STUDY_RESULTS.md"),
    ("200题 crossfit", "docs/CROSSFIT_REFINEMENT_RESULTS.md"),
    ("多预算20题 pilot", "docs/BUDGET_PILOT_RESULTS.md"),
    ("多预算150题主测试及50题补充", "docs/BUDGET_LARGE_RESULTS.md"),
    ("全动作预算选择", "docs/FULL_BUDGET_SELECTION_PROTOCOL.md"),
    ("双锚点与独立动作头", "docs/ANCHOR_REFINEMENT_RESULTS.md"),
    ("E24 跨模型及 batch 资源测量", "docs/MEASURED_COST_LATENCY_RESULTS.md"),
    ("batch-aware 16题训练预览", "docs/BATCH_VOC_DEVELOPMENT_PREVIEW.md"),
    ("batch-aware 独立64题", "docs/BATCH_VOC_INDEPENDENT_RESULTS.md"),
    ("Joint v2 方法", "docs/JOINT_VOC_V2_METHODS.md"),
    ("Joint v2 独立128题", "docs/JOINT_VOC_V2_RESULTS.md"),
    ("LoRA 独立128题确认", "docs/LORA_VOC_CONFIRMATION_RESULTS.md"),
    ("batch 长尾与19维费用模型", "docs/BATCH_TAIL_OPTIMIZATION_PLAN.md"),
    ("Stage A 640题训练及32题测试", "docs/BATCH_TAIL_STAGE_A_RESULTS.md"),
    ("Restart-risk 64题", "docs/RESTART_RISK_RESULTS.md"),
    ("Advantage A64", "docs/ADVANTAGE_VOC_RESULTS.md"),
    ("冻结 B64 复核", "docs/ADVANTAGE_REPLICATION_RESULTS.md"),
    ("Advantage 特征及候选扩展", "docs/ADVANTAGE_VOC_MODEL_BANK_EXTENSION.md"),
    ("收益重加权8设置", "artifacts/advantage-reweight-development-20261112/run/REPORT.json"),
    ("阶段费用5设置", "artifacts/stage-cost-development-20261112/run/REPORT.json"),
    ("MLP 非线性收益8设置", "docs/NONLINEAR_GAIN_DEVELOPMENT_RESULTS.md"),
    ("修复/损害分解8设置", "docs/TRANSITION_GAIN_DEVELOPMENT_RESULTS.md"),
    ("动作均值控制", "docs/MEAN_GAIN_CONTROL_RESULTS.md"),
    ("收益收缩2设置", "docs/SHRUNK_GAIN_DEVELOPMENT_RESULTS.md"),
    ("最新 STOP 收益 LoRA", "docs/STOP_GAIN_LORA_RESULTS.md"),
    ("训练地点及历史", "docs/TRAINING_HISTORY.md"),
    ("baseline 实现边界", "docs/BASELINE_COMPARISON_STATUS.md"),
    ("三个实验与 Chinchilla 的对应", "docs/COMPUTE_OPTIMAL_EXPERIMENT_MAPPING.md"),
    ("A/B 三个实验完整对比", "artifacts/advantage-comparison-20261112/COMPARISON.json"),
    ("累计费用闭账", "artifacts/stop-gain-lora-20261112/FINAL_ALLOCATION.json"),
    ("临时云资源删除核验", "artifacts/stop-gain-lora-20261112/CLEANUP_VERIFIED.json"),
    ("配对标签与噪声诊断", "artifacts/transition-gain-development-20261112/NOISE_DIAGNOSTICS.json"),
    ("最终模型拟合/留出差距", "artifacts/stop-gain-lora-20261112/GENERALIZATION_DIAGNOSTICS.json"),
]
EXTRA_INPUTS = [
    "artifacts/advantage-voc-20261112/figures/measurements.csv",
    "artifacts/advantage-replication-20261112/figures/measurements.csv",
    "artifacts/nonlinear-gain-development-20261112/run-2/REPORT.json",
    "artifacts/transition-gain-development-20261112/run/REPORT.json",
    "artifacts/mean-gain-control-20261112/run/REPORT.json",
    "artifacts/shrunk-gain-development-20261112/run/REPORT.json",
    "artifacts/stop-gain-lora-20261112/DEVELOPMENT_REPORT.json",
    "artifacts/stop-gain-lora-20261112/NEXT_COMPUTE_ESTIMATE.json",
]


def clean(s):
    return str(s).replace("\u2014", " - ").replace("\u2013", "-").replace("\u2011", "-")


def p(s, style="body"):
    return Paragraph(clean(s), ST[style])


def text(s, style="body"):
    return p(escape(clean(s)), style)


def section(s):
    return text(s, "h2")


def note(s):
    cell = Table([[p(s, "callout")]], colWidths=[CW])
    cell.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),LIGHT),
                             ("BOX",(0,0),(-1,-1),.5,colors.HexColor("#c9dde4")),
                             ("LEFTPADDING",(0,0),(-1,-1),12), ("RIGHTPADDING",(0,0),(-1,-1),12),
                             ("TOPPADDING",(0,0),(-1,-1),10), ("BOTTOMPADDING",(0,0),(-1,-1),10)]))
    return cell


def table(headers, rows, widths, tiny=False):
    widths = [CW*v/sum(widths) for v in widths]
    data = [[text(x, "head") for x in headers]]
    data += [[text(x, "tinycell" if tiny else "cell") for x in r] for r in rows]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    commands = [("BACKGROUND",(0,0),(-1,0),NAVY), ("VALIGN",(0,0),(-1,-1),"TOP"),
                ("LEFTPADDING",(0,0),(-1,-1),7), ("RIGHTPADDING",(0,0),(-1,-1),7),
                ("TOPPADDING",(0,0),(-1,-1),6 if not tiny else 5),
                ("BOTTOMPADDING",(0,0),(-1,-1),6 if not tiny else 5),
                ("LINEBELOW",(0,0),(-1,0),.7,TEAL)]
    for i in range(1,len(data)):
        commands += [("BACKGROUND",(0,i),(-1,i),colors.HexColor("#f1f5f7") if i%2 else colors.white),
                     ("LINEBELOW",(0,i),(-1,i),.3,colors.HexColor("#dce6ec"))]
    t.setStyle(TableStyle(commands))
    t.spaceAfter = 7
    return t


def refs(*ids):
    s = "本页来源： " + " · ".join(f'<link href="{URL}{SOURCES[i-1][1]}" color="#008c91">[S{i:02d}]</link>' for i in ids)
    return p(s, "source")


def fig(name, height=None):
    img = Image(str(TMP / name))
    ratio = img.imageHeight/img.imageWidth
    return Image(str(TMP / name), width=CW, height=height or CW*ratio)


PAGES = []


def page(title, subtitle, *items):
    PAGES.append((title, [text(title,"title"),text(subtitle,"subtitle"),*items]))


class PageBox(Flowable):
    """A checked, fixed page: any accidental overflow fails the build."""
    def __init__(self, title, items):
        super().__init__()
        self.title, self.items = title, items
        self.width, self.height = CW, CH
    def wrap(self, aw, ah):
        self.layout=[]
        used=0
        for item in self.items:
            before=item.getSpaceBefore()
            after=item.getSpaceAfter()
            ww,hh=item.wrap(CW,CH)
            self.layout.append((item,before,hh,after))
            used+=before+hh+after
        if used>CH+.1:
            raise ValueError(f"Page '{self.title}' overflows by {used-CH:.1f} pt ({used:.1f}/{CH:.1f})")
        self.used=used
        return self.width,self.height
    def draw(self):
        y=CH
        for item,before,hh,after in self.layout:
            y-=before+hh
            item.drawOn(self.canv,0,y)
            y-=after


def doc_header(c, doc):
    c.setFillColor(TEAL)
    c.rect(0,H-7,W,7,fill=1,stroke=0)
    c.setFont("CN",8)
    c.setFillColor(GREY)
    c.drawString(LEFT,H-32,"VoC | 全阶段方法与结果总结")
    c.drawRightString(W-RIGHT,H-32,"2026-11-12 · panfeng-jiang")
    c.setStrokeColor(colors.HexColor("#dce6ec"))
    c.line(LEFT,31,W-RIGHT,31)
    c.setFont("CN",7.5)
    c.drawString(LEFT,18,"证据快照 c04182a · GSM8K 为主 · 历史金额为规划口径")
    c.drawRightString(W-RIGHT,18,f"{doc.page:02d} / {len(PAGES):02d}")
    if doc.page <=len(PAGES):
        title=PAGES[doc.page-1][0]
        c.bookmarkPage(f"page{doc.page}")
        c.addOutlineEntry(title,f"page{doc.page}",level=0)


def measurements(cohort):
    folder="advantage-voc-20261112" if cohort=="A" else "advantage-replication-20261112"
    with (ROOT / "artifacts" / folder / "figures/measurements.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==22
    return rows


def appendix_rows(cohort):
    out=[]
    for r in measurements(cohort):
        name=r["configuration_id"].split("::")[-1].replace("_batch_8","")
        name=name.replace("AdvantageVoC_price_","VoC p=")
        name=name.replace("MatchedConfidence","匹配Conf ").replace("Confidence","Conf ")
        out.append([name,f"{float(r['accuracy'])*100:.3f}",f"{float(r['full_generated_tokens']):.2f}",
                    f"{float(r['gpu_usd_per_query'])*1000:.4f}",f"{float(r['request_latency_mean_seconds']):.2f}"])
    return out


def cpu_rows():
    configs=[("重加权", "advantage-reweight-development-20261112/run/REPORT.json"),
             ("阶段费用", "stage-cost-development-20261112/run/REPORT.json"),
             ("MLP", "nonlinear-gain-development-20261112/run-2/REPORT.json"),
             ("修复/损害", "transition-gain-development-20261112/run/REPORT.json"),
             ("均值控制", "mean-gain-control-20261112/run/REPORT.json"),
             ("收益收缩", "shrunk-gain-development-20261112/run/REPORT.json")]
    rows=[]
    for family,path in configs:
        d=json.loads((ROOT/"artifacts"/path).read_text())
        for r in d.get("trials",d.get("candidates",[])):
            i=r["index"]
            cfg=r.get("config",{})
            if family=="重加权": desc=f"α={cfg['alpha']:g}; old={cfg['old_weight']:g}"
            elif family=="阶段费用": desc=f"{r['kind']}; α={r['alpha']:g}"
            elif family=="MLP": desc=f"h={cfg['width']}; decay={cfg['decay']:g}; rank={cfg['rank_weight']:g}"
            elif family=="修复/损害": desc=f"{cfg['feature_mode']}; α={cfg['alpha']:g}"
            elif family=="均值控制": desc="动作收益均值; 保留状态费用/STOP概率"
            else: desc=cfg['mode']
            metric=(f"RMSE改善 {r['wall_rmse_reduction_percent']:+.3f}%" if family=="阶段费用" else
                    f"同token ΔA {r['fixed512_token_cap_accuracy_advantage_pp']:+.3f}pp")
            rows.append([f"{family} {i+1}"+(" *" if i==d.get('selected_index') else ""),desc,metric,"未通过"])
        assert not d['engineering_gate_passed']
    assert len(rows)==32
    return rows


def make_pages():
    page("VoC：全阶段方法与结果总结", "Value of Computation · 截至 2026-11-12 · 团队：Wenhe Ma / Panfeng Jiang / Zhuowei Chen",
         note("目前已测到真实的推理资源与准确率取舍，也出现过局部有利结果；但尚未在独立复核中证明 VoC 稳定优于完整 baseline 前沿。"),
         section("最值得保留的结果"),
         table(["证据", "实际观察", "解释"],[
             ["Restart-risk 独立64题", "成本模式比 Fixed512 少37.3% tokens、26.6% GPU费用、36.2%时间，少答对1题", "真实取舍；不等于同准确率改进"],
             ["LoRA 独立128题", "主配置 +2.34pp；GPU费用 -2.75%；时间 -14.23%", "时间改善较明确；准确率和美元区间仍跨0"],
             ["Advantage A64", "80%目标下前沿约省17.1% tokens、17.4%费用、16.6%时间", "小样本混合前沿；可达性不稳定"],
             ["冻结复核 B64", "主配置与 Fixed512 同为75%，GPU费用高45.8%，时间高9.9%", "A64优势未复现；不能挑选A64作最终结论"],
         ],[1.05,2.5,1.45]),
         section("最新阶段与预算"),
         p("已完成 STOP-relative LoRA 的4个留出模型和1个最终模型训练。新模型留出收益排序为57.35%，低于均值诊断68.67%；同token前沿差为-3.002pp，未通过门槛，未部署。"),
         p("闭账保守累计规划约 <b>USD69.59 / 已授权70</b>，约剩USD0.41规划余量。本轮临时GPU、启动盘和镜像已删除；原始两台停止的VM及磁盘保留。该金额不是账单或优惠券余额。"),
         section("如何阅读"),
         text("第2-3页：指标与全阶段索引；第4-10页：早期到 batch/LoRA 的方法；第11-13页：A/B测试、三个目标实验与等高线；第14-18页：后续诊断、训练和下一步；第19-24页：完整配置附录和证据链接。", "small"),
         refs(17,20,21,22,30,35,36))

    page("统一口径：我们到底优化什么", "固定回答模型，在可观测的同一推理前缀上选择下一项计算。",
         section("控制器及动作空间"),
         text("最初动作是 STOP、CONTINUE、VERIFY、RESTART；后续扩展为 STOP / CONTINUE128 / CONTINUE512 / CONTINUE1536 / VERIFY512 / RESTART512。STOP也会调用共同的最终回答阶段，不表示放弃作答。大部分实测为一个检查点的一次动作决策，随后按固定规则完成答案；尚不是多步最优推理控制。"),
         text("原始目标为 Q(s,a)≈E[正确指示值-λC | 同一前缀s，强制动作a]。通过同前缀受控分叉估计动作价值；价值只对应已固定的后续完成策略，不等于所有未来控制都最优的Q函数。", "small"),
         note("Fixed512 = 同一个回答LLM + 最多256 tokens前缀 + 最多512 tokens继续推理 + 共同的最终回答上限4096。它不是“整条答案只能512 tokens”。"),
         section("三个资源量必须分别测量"),
         table(["变量", "报告口径"],[
             ["A：准确率", "按原阶段评分器、问题及重复数计算。pp是百分点；相同样本准确率不证明总体等效。"],
             ["T：完整生成tokens", "通常包含前缀、动作和最终回答；早期增量token与锚点试验会另行标明。并非美元费用的等价单位。"],
             ["C：GPU费用", "SKU GPU单价 × 整批计费wall time / (3600 × batch题数)。表中常用USD/千题；计入测得的控制器/规划/工具开销。"],
             ["L：平均响应时间", "平均每题请求延迟，不能再除以batch大小。CPU/RAM全机费用与GPU-only费用分别留档。"],
             ["离线投入", "标签采样、模型训练、镜像加载、空闲和存储计入阶段预算，不能混作单题部署推理费用。"],
         ],[1.05,3.95]),
         section("证据等级及比较规则"),
         text("① 独立官方test；② 未参加拟合的官方train留出题；③ 训练题交叉验证/开发重放；④ 拟合题预览。四类分开报告，不能拼成一条准确率进步曲线。前沿线段是假设按整批随机选择策略的期望混合，不是新增实测点。"),
         text("同质量最省tokens、最省钱、最快可能由不同策略混合实现；同预算用“资源不超过上限”求最大准确率。比较应包括固定预算、置信度、Verify、旧控制器和accuracy-only对照，而不只挑Fixed512。", "small"),
         refs(1,12,15,32,33))

    ledger=[
        ["01", "20题最初试跑", "线性Q/排序/校准；答案128", "格式截断严重"],
        ["02", "同20题长答案", "4096回答 + Verify v2 + FP16", "有效输出恢复"],
        ["03", "20题离线 / 新30题", "λ扫描；重复数2→4；格式审计", "开发优势未稳健确认"],
        ["04", "100题 GainCost", "收益/费用头；confidence/SelfAssess", "主测试弱于固定推理"],
        ["05", "200题 crossfit", "5×4折；共享λ收益头", "未通过训练门槛"],
        ["06", "多预算20题", "0/128/512/1536；32策略点", "节省65.5%T，损失7.5pp"],
        ["07", "多预算150+50题", "320拟合；全预算选择108候选", "未抬升完整前沿"],
        ["08", "CPU锚点改进", "512/最大预算锚点；独立动作头", "2种均未通过门槛"],
        ["09", "E24资源矩阵", "3模型×batch1/4/8；42配置", "batch8少T仍可能更贵"],
        ["10", "batch-aware 16/64", "批次成本预测；59配置", "16题预览优势未复现"],
        ["11", "Joint v2 512/128", "6动作 + 物理费用约束规划", "主配置全部fallback"],
        ["12", "LoRA 512/128", "独立语义编码器 + 价值头", "对Fixed512有局部利好"],
        ["13", "19维费用 / Stage A", "配对成本、beam、640拟合/32测", "误差变小；主策略fallback"],
        ["14", "Restart-risk 64", "收益/排序损失 + 重启尾部校准", "真取舍；未胜强置信度"],
        ["15", "Advantage A64", "896训练库；8种头；22实测配置", "局部前沿提升"],
        ["16", "冻结 B64", "同模型、同22配置、不同test题", "优势未复现"],
        ["17", "32个CPU设置", "重加权/费用/MLP/修复/均值/收缩", "全部工程门槛失败"],
        ["18", "STOP收益 LoRA", "4折+最终模型；312开发对照", "泛化差，未部署"],
    ]
    page("全部已尝试的方法索引", "按研究阶段组织；同一问题及缓存多次复用，行间样本数不能相加。",
         table(["阶段","数据/阶段","方法","结果定位"],ledger,[.4,1.1,2.2,1.3],tiny=True),
         Spacer(1,9),
         text("工程与复现工作贯穿各阶段：解析/评分审计、原始数据哈希、选择封存、预算保护、故障恢复、全部无效答案保留、序列化权重与决策重算。图与表只使用已有实验记录，本报告没有新增付费计算。", "small"),
         refs(2,3,5,6,7,9,12,14,16,17,19,20,21,22,30))

    page("早期试跑：先修复测量有效性", "20题训练试跑、独立30题，以及增加rollout重复数。",
         table(["阶段", "主要设置", "结果"],[
             ["最初20题", "20状态/120 rollouts；13拟合+7校准；最终答案128", "STOP 30%、继续22.5%、重启20%；88/120无效，89次触及128上限；Verify无可执行项。"],
             ["同20题 v2", "答案上限4096；移除简短回答要求；原生FP16；130 rollouts", "STOP75%、继续85%、重启70%；0无效/0截断。答案平均212.5、最大406 tokens。"],
             ["Verify v2", "货币/LaTeX/百分数/分数解析 + 安全算术AST", "5/20题可验证，全部算式为真；匹配子集继续与Verify均9/10。尚未显示纠错增益。"],
             ["20题离线开发", "9个λ；固定规则前沿；bootstrap；成本摊销", "复用7题校准集，同85.7%时536 vs864 tokens，省37.9%。不是独立证据。"],
         ],[.9,1.9,2.2]),
         section("独立官方test 30题：增大重复数没有解决泛化"),
         table(["策略", "严格评分准确率", "完整tokens/题"],[
             ["STOP", "61.67%", "593.02"], ["CONTINUE512", "71.67%", "939.55"],
             ["Verify-else-STOP", "65.00%", "716.77"], ["RESTART512", "75.00%", "1072.53"],
             ["VoC：2次→4次标签，λ=.1", "61.67% → 63.33%", "661.17 → 664.10"],
         ],[2.35,1.35,1.3]),
         text("4次标签版本比继续推理省29.32% tokens、28.92%时间，但少8.33pp。相同token预算前沿差-0.38pp，95%区间[-5.66,+2.07]。增加的是同题重复数，不是问题多样性。", "small"),
         text("解盲后的数值格式审计把4个答案改判正确；敏感性分析变为同token +1.60pp，区间[-2.95,+4.48]。原始结果仍保留，不能用事后评分替代主结果。初次多检查点采样曾在4状态/23 rollouts中断，未形成独立结论。", "small"),
         refs(2,3,4,5))

    page("收益学习：GainCost 与 crossfit", "从直接回归效用，转向配对收益、费用、排序与更严格的训练侧选择。",
         section("100题 GainCost：模型更多，主要测试仍未胜出"),
         text("100题按70/30拟合和校准，每动作4次重复，共1292 rollouts。比较GainCost、confidence、旧控制器的6档λ，加入固定策略、旧20题模型和SelfAssess，共24策略。50题是封存主测试；后续100题及合并150题仅作补充。"),
         table(["比较", "准确率 / tokens", "结论"],[
             ["50题主VoC λ=.1", "61.00% / 1008.09", "固定继续66.00% / 977.93；-5pp且多3.08%T。"],
             ["合并150题 λ=.1", "67.00% / 1005.54", "固定继续68.33% / 933.42；未形成资源优势。"],
             ["合并150题 λ=0", "69.00% / 962.80", "同token前沿+0.67pp，区间[-4.67,+3.59]。"],
             ["合并150题 λ=.8", "64.00% / 488.27", "全部STOP，少47.69%T，损失4.33pp；并非自适应进步。"],
         ],[1.5,1.3,2.2]),
         text("Counts-only 为66% / 1009.76T，完整特征67%；No-Verify为68.33% / 1025.78T，收益区间仍跨0。SelfAssess多一次LLM自评调用，64.67% / 881.57T；它不是CoT2-Meta的忠实复现。主要动作偏向重启/验证，动作排序约49%-53%。", "small"),
         section("200题 crossfit：避免每个λ单独学出不一致价值"),
         text("新增100题后共200题、2604 rollouts、约141万生成tokens。5个外折/4个内折选择50种特征、ridge及风险设置；6档λ共享收益头并保留继续推理fallback。"),
         table(["λ", "OOF准确率", "完整tokens", "相对继续的取舍"],[
             ["固定继续", "81.125%", "880.34", "参考"],
             ["0.10 主配置", "80.125%", "843.42", "少4.19%T，少1pp；同T -0.476pp"],
             ["0.40", "78.375%", "672.55", "少23.60%T，少2.75pp"],
             ["0.80", "76.625%", "601.65", "少31.66%T，少4.50pp"],
         ],[.9,1,1,2.1]),
         text("主门槛要求至少省10%T、准确率损失≤2pp、效用非负且优于策略混合前沿；主配置只满足质量容忍条件。没有启动新的独立确认。以上为训练OOF，尚无对应的真实美元与延迟改善。", "small"),
         refs(6,7))

    page("多推理预算：真实取舍与选择失败", "0 / 128 / 512 / 1536预算；所有阶段均保留共同的最终回答阶段。",
         section("Pilot A20：用户最早认可的“65.5%”结果"),
         table(["策略", "准确率", "tokens/题", "时间/题"],[
             ["Fixed0", "70.0%", "458.62", "11.16s"],
             ["Fixed128", "72.5%", "568.98", "13.82s"],
             ["Fixed512", "72.5%", "914.73", "22.18s"],
             ["Fixed1536", "77.5%", "1329.85", "32.10s"],
             ["VoC λ=.4", "75.0%", "939.70", "混合11长/9停"],
         ],[1.45,1,1.15,1.4]),
         text("低成本λ=.8全部STOP：比长推理少65.51%T，但准确率从77.5%到70%。λ=.4相同token前沿差只有+0.064pp，区间[-15.83,+5.44]。这是明确的成本/质量取舍，尚非控制器优越性。", "small"),
         section("B150主测试、C50尾部补充与320题训练"),
         table(["B150策略", "准确率", "tokens/题"],[
             ["Fixed0 / Fixed128", "63.00% / 63.33%", "494.94 / 585.40"],
             ["Fixed512 / Fixed1536", "71.00% / 72.67%", "918.48 / 1341.02"],
             ["原VoC λ=.1", "71.33%", "1155.07"],
             ["全预算选择D", "69.00%", "1048.18"],
         ],[2.1,1.35,1.55]),
         text("原VoC比Fixed512高0.33pp、却多25.76%T；同token前沿差-1.04pp。D把训练选择扩展到全部0/128/512/1536动作，共108个CPU候选，仍为-2.76pp。C50的VoC为73%，合并200题为71.75%；补充样本受运行时筛选影响，不能替代B150主结果。", "small"),
         section("CPU双锚点与独立动作头"),
         text("以512或最大预算为默认动作，分别试共享收益头、各动作独立头；固定512保留为候选。训练OOF准确率均由71.67%到72.50%，但增量tokens分别多12.16%、8.07%，效用均值减1个标准误都为负。两种门槛均失败，无GPU确认。此处tokens只计共享前缀之后的增量。", "small"),
         refs(8,9,10,11))

    page("E24：为什么 batch=8 会反而更贵", "24道开发题 · 3个回答模型 · batch=1/4/8 · 42配置 · 1008请求。",
         table(["0.6B 配置", "准确率", "tokens", "GPU$/千题", "时间s"],[
             ["b1 Fixed512", "18/24", "872.12", "1.1542", "19.52"],
             ["b1 Fixed1536", "19/24", "1166.92", "1.5392", "26.03"],
             ["b1 Full-VoC", "19/24", "982.25", "1.2924", "21.85"],
             ["b4 Fixed1536", "18/24", "1168.08", "0.6659", "45.04"],
             ["b4 Full-VoC", "18/24", "995.12", "0.6240", "40.16"],
             ["b8 Fixed512", "18/24", "875.21", "0.2119", "28.66"],
             ["b8 Fixed1536", "19/24", "1169.62", "0.3917", "52.98"],
             ["b8 Full-VoC", "18/24", "990.62", "0.4915", "61.14"],
         ],[1.7,.75,.85,1, .7]),
         section("同样减少tokens，费用方向也会改变"),
         text("b1对长推理：同19/24准确率，VoC少15.83%T、16.04%费用及时间。b4：同18/24，少14.81%T、6.29%费用、10.82%时间。b8：少15.30%T，却多25.48%费用、15.41%时间，并少答对一题；对同18/24的Fixed512更贵131.92%。"),
         note("整批费用由实际批次wall time决定。异质动作的重启、重分组、多次提交和长尾延长占卡时间；平均输出tokens减少，不能保证GPU计费下降。"),
         section("跨模型结果与边界"),
         text("Qwen3-1.7B/4B只测固定策略，没有为其训练VoC。4B Fixed128从b4到b8均24/24，GPU费用从0.5412降到0.3106美元/千题，省42.60%，但平均响应36.60→42.02秒，慢14.81%。这表明费用和延迟也存在独立取舍。"),
         text("4B开发题24/24不等于总体100%准确率；跨模型前沿中0.6B VoC并未领先。跨模型策略混合还假设模型常驻且可分流，未计切换和冷启动，不能当作实际路由器成果。单一seed且10个无效答案均保留。", "small"),
         refs(12))

    page("batch-aware：早期好结果来自哪里", "区分16题训练计时预览与64题独立测试，避免把两个阶段混为一谈。",
         section("曾报告给你的有利表：16题训练预览"),
         table(["目标", "当时的结果", "证据性质"],[
             ["同75%准确率", "费用省5.60%；时间基本持平（慢0.26%）", "16道训练计时题，2个block"],
             ["同80%准确率", "费用省49.81%；时间省20.88%", "59配置的开发前沿预览"],
             ["Fixed512费用预算", "81.25% vs 76.56%，+4.69pp", "不是独立64题结果"],
             ["17.22秒响应预算", "+4.58pp；放宽24.05秒时持平", "相同期望预算的混合比较"],
             ["费用+时间同时约束", "$0.751/千题与24.05秒：+4.69pp", "尚未确认的开发发现"],
         ],[1.2,2.25,1.55]),
         section("独立64题：主配置变成更低成本、也更低准确率"),
         table(["主配置对比", "BatchVoC b8", "Fixed512 b8"],[
             ["准确率", "43/64 = 67.19%", "45/64 = 70.31%"],
             ["完整tokens/题", "690.08", "968.66"],
             ["GPU美元/千题", "0.55796", "0.83938"],
             ["平均响应时间", "18.43秒", "25.40秒"],
         ],[1.6,1.7,1.7]),
         text("费用少33.53%、时间少27.44%，但准确率差-3.125pp，区间[-10.94,+3.13]。全部59配置/3776请求均保留，正price VoC24个，对照35个。"),
         text("同75%样本准确率：费用可省44.22%，但时间增加12.16%；bootstrap仅57.82%抽样同时可达。80%不可达。同Fixed512费用预算-1.76pp，时间预算-1.88pp，联合预算-1.76pp，均未证实完整前沿优势。", "small"),
         note("因此：49.8%费用节省与+4.69pp是真实的训练开发观察；它们没有在随后独立64题中复现。报告保留两者，不用预览覆盖测试结论。"),
         refs(13,14))

    page("Joint v2 与首轮 LoRA 控制器", "回答Qwen3-0.6B始终冻结；LoRA训练的是独立的控制编码器及预测头。",
         section("Joint v2：准确率、美元费用和延迟联合规划"),
         text("512题训练库；新增128题采集6个均匀动作和混合动作批次，共608批/4864 outcomes。收益以CONTINUE512为参照；分别预测正确率、生成tokens与提交输入tokens。ridge/RBF等12设置；非负物理成本模型；资源约束、质量缓冲和基线fallback。"),
         table(["128题独立train留出", "准确率", "GPU$/千题", "时间s"],[
             ["Fixed512", "99/128 = 77.34%", "0.715", "23.43"],
             ["主JointVoC guarded 1/1", "99/128 = 77.34%", "比参考+1.32%", "比参考+1.67%"],
             ["探索性utility配置", "103/128 = 80.47%", "0.807", "23.12"],
             ["FixedVerify512", "103/128 = 80.47%", "0.727", "23.62"],
             ["Fixed1536", "104/128 = 81.25%", "1.291", "32.69"],
         ],[2.1,1.1,1, .8]),
         text("主配置16/16批全部回到CONTINUE512；保守约束保护了质量，却没有自适应收益。探索配置达到Verify的正确数但更贵。同75%质量费用+28.67%、时间+28.00%，不构成前沿提升。", "small"),
         section("LoRA 512题：局部对Fixed512改善，但完整前沿未领先"),
         text("rank8、alpha16、q_proj/v_proj共56处，附64维head；可训练参数1,216,850，4 epochs。另128道未参与拟合的train题独立确认，12配置/1536请求。与上一行128题不是同一批，不能直接比较绝对准确率。"),
         table(["独立128题", "主LoRA 1/1", "Fixed512"],[
             ["准确率", "95/128 = 74.22%", "92/128 = 71.88%"],
             ["GPU$/千题 / 时间", "0.633 / 19.06秒", "0.651 / 22.22秒"],
             ["改进及95%区间", "+2.34pp [-3.91,+8.59]", "费用省2.75% [-0.20,+5.90]"],
         ],[1.4,1.85,1.75]),
         text("时间节省14.23%，区间[10.35,17.68]；完整tokens省15.97%。不过同75%质量仍比完整baseline前沿贵20.39%；主费用预算下准确率-0.82pp，联合预算+1.17pp的区间跨0。不能由单一Fixed512局部对比推出全面领先。", "small"),
         refs(15,16,17))

    page("长尾费用、fallback 与 Restart-risk", "重点解决 batch=8 的异质动作成本与保守规划全部退回基线的问题。",
         section("配对19维费用预测：预测更准，不等于实际更省钱"),
         text("在已有128题/608资源上下文上，费用特征由7维扩展至19维：top2负载、离散度、长尾差、继续/最终回答代理量、动作交互。采用配对资源差拟合、分组交叉验证、单侧经验缓冲和beam规划；保留参考及均匀动作计划。"),
         text("批次wall-time RMSE由11.745→10.086秒，降低14.13%；延迟RMSE由2.536→2.288秒，降低9.80%。风险质量下限仍导致训练16/16批fallback；点估计下限未通过MC质量门槛。", "small"),
         section("Stage A：640题训练、32道新留出题"),
         table(["配置", "正确数", "GPU$/千题", "时间s"],[
             ["Fixed512", "22/32", "0.728", "22.45"],
             ["主TailVoC 1/1", "21/32", "0.730", "22.56"],
             ["风险floor 1/1", "22/32", "0.723", "22.36"],
             ["point floor 1.1", "22/32", "0.905", "20.80"],
         ],[2.1,.8,1.1,1]),
         text("主配置4/4批fallback，费用+0.34%、时间+0.47%。一个答案差异也伴随重新生成的前缀不同，不能解释为冻结回答模型训练变差。风险floor的不足1%费用差没有确立显著节省。", "small"),
         section("Restart-risk：成功产生真实低成本模式，仍未胜强对照"),
         table(["独立64题配置", "准确率", "tokens", "GPU$/千题", "时间s"],[
             ["Fixed512", "53/64", "874.53", "0.66084", "22.04"],
             ["主Risk .05", "51/64", "785.41", "0.81390", "19.91"],
             ["成本Risk .20", "52/64", "548.27", "0.48508", "14.05"],
             ["Confidence .80", "53/64", "605.56", "0.62803", "15.46"],
         ],[1.6,.7,.8,1.1,.8]),
         text("新增相对继续的收益MSE、多price排序损失与尾部风险校准，主策略不再整批fallback。成本模式省37.31%T、26.60%费用、36.25%时间，少答对1题；而置信度基线同53/64也能省30.76%T、4.97%费用、29.85%时间。同80%前沿仅省0.18%T、2.20%费用且慢1.68%。", "small"),
         refs(18,19,20))

    page("Advantage A64 与冻结 B64", "新256道拟合题补入旧640题；A/B各22个真实配置，测试集互不重叠。",
         text("先比较base/语义PCA/完整1024语义特征的ridge与boost等8种收益头，复用一次编码器前向；最终选full_ridge1000，主price=.05。A64后冻结同模型同配置到B64，不用B64调价。每组8个正price候选、14个对照、1408请求。", "small"),
         fig("ab_cost_accuracy.png"),
         text("图1 | 各点来自真实测量；线是整批策略混合的期望前沿。灰线包含全部14个对照；青线为8个正price VoC。红点是事前主配置，不是事后最优点。A/B题集和参考费用不同，不能横向连成训练进步曲线。", "small"),
         table(["直接对Fixed512", "A64", "B64"],[
             ["Fixed512", "47/64；$0.6595；24.17s", "48/64；$0.6793；22.35s"],
             ["主price=.05", "50/64；$1.1038；24.28s", "48/64；$0.9905；24.56s"],
             ["成本price=.20", "49/64；$0.5932；17.11s", "43/64；$0.6664；17.05s"],
             ["主费用变化", "+67.38%", "+45.80% [23.07,66.57]"],
         ],[1.25,1.85,1.9]),
         text("A64最高观测点price=.025为54/64=84.38%，但它不是主配置。B64主配置准确率同为75%，却多9.17% tokens、45.80%费用和9.89%时间。B64低成本price=.20少7.81pp，费用仅少1.90%且区间跨0。A64的局部优势没有独立复现。", "small"),
         refs(21,22,23,34))

    page("三个目标实验：当前真实答案", "主要以A64/B64完整对照前沿比较；latest模型只有开发重放，没有新独立实测。",
         table(["目标与约束", "A64：初次测试", "B64：冻结复核"],[
             ["① 同75%准确率", "tokens省1.55%；费用多5.43%；时间省0.37%", "tokens多32.37%；费用多43.14%；时间多33.15%"],
             ["① 同80%准确率", "tokens省17.08%；费用省17.37%；时间省16.63%", "双方候选无法达到80%，不能给出节省率"],
             ["② 同Fixed512 token上限", "936.78T：+3.17pp\n95%区间[-3.47,+7.97]", "886.58T：-3.84pp\n95%区间[-7.88,+0.78]"],
             ["② 同Fixed512 GPU费用上限", "$0.6595/千题：-0.54pp", "$0.6793/千题：-7.68pp"],
             ["② 同Fixed512时间上限", "24.17秒：+3.24pp", "22.35秒：-4.04pp\n95%区间[-8.09,+0.55]"],
             ["③ 主配置费用+时间联合上限", "$1.1038和24.28秒：+3.29pp\n区间[-3.13,+7.83]", "$0.9905和24.56秒：-3.03pp\n区间[-6.33,+1.56]"],
             ["③ Fixed512双资源上限", "-0.52pp", "-7.68pp"],
         ],[1.35,1.825,1.825]),
         section("统计与可达性边界"),
         text("A/B以8题为分组bootstrap，保留整批相关性，10,000次抽样。A64同80%仅60.93%抽样同时可达；B64同75%为74.91%。不把不可达抽样删掉后声称一个无条件95%区间。表中费用及时间的最小化分别求解，不代表一个部署策略同时实现三项节省。", "small"),
         text("上表中百分比节省按1-VoC资源/baseline资源计算；多支出单独写“多”。所有准确率差均为pp，而不是相对百分数。A/B分别报告，不事后合并制造显著性。", "small"),
         section("最新模型对三个目标的状态"),
         text("STOP收益LoRA在256道开发题、312点对照下，同Fixed512的883.51T上限为-3.002pp。8档正price均低于Fixed512开发MC质量，因此尚无同该质量省资源证据；没有新美元/延迟实测，不能给它补画部署成本曲面。"),
         refs(21,22,30,34))

    page("等高线：从真实配置得到可达区域", "B64费用与平均响应时间联合约束；两张图使用相同坐标与色阶。",
         fig("b64_joint_contours.png"),
         text("图2 | 横轴GPU费用上限，纵轴响应时间上限，蓝色等高线表示该双预算下可达到的最高期望准确率。点为22个实测配置；红十字为共同的Fixed512预算。灰色区域为该策略族无法满足约束的预算。密集网格没有增加实测样本。", "small"),
         section("如何计算，而不是预先指定曲线形状"),
         text("对每组实测策略i保存(Ai,Ci,Li)，求 A*(c,l)=max Σwi Ai；约束ΣwiCi≤c、ΣwiLi≤l、Σwi=1、wi≥0。wi表示按整批独立选择策略的概率。采用相同问题上的完整对照池与VoC池分别求解。"),
         note("曲线的形状由观测点和混合可达性决定；不会人为画成U形，也不会把 Jλ 的平方惩罚曲线称为“实测等成本线”。"),
         section("关于 tokens-accuracy 关系，我们目前能说什么"),
         text("可以估计同一模型、题集、硬件和部署设置下的经验效率前沿。tokens、准确率两坐标仍不足以唯一确定美元费用：相近(T,A)的批次可能因长尾或工具调用而费用不同。对照甚至可能以更少tokens和更少美元达到相同准确率。"),
         text("尚未识别跨模型共同的比例定律，也没有证据表明等高线挤得最密的位置必然为最优策略。最优点依赖具体质量目标或资源上限；若用红线表示最优前沿，必须允许它由baseline构成。当前B64多个预算区间正是对照更优。", "small"),
         refs(12,22,30,33,34))

    page("32个CPU开发设置：全部保留", "在已有缓存上改进模型和费用预测，无新GPU推理测试；完整配置见第19-20页。",
         table(["方法 / 个数", "改动", "关键结果"],[
             ["收益重加权 / 8", "ridge100/1000 × old权重0/.1/.25/1；收益与STOP概率一致约束", "最好同T差-0.439pp；仍未过门槛。"],
             ["分阶段费用 / 5", "分别预测继续/最终回答份额；constant/summary/full特征", "最好批次RMSE仅改善0.100%，远低5%门槛。"],
             ["非线性MLP / 8", "宽32/64 × decay.01/.1 × rank权重0/.25", "最好同T差-0.781pp；更复杂拟合无前沿收益。"],
             ["修复/损害分解 / 8", "g=(1-pStop)q_fix-pStop q_harm；因果或语义特征", "排序60.53→62.65%，MSE约降2.8%，仍未通过。"],
             ["动作均值 / 1", "只用其他fold的每动作平均收益；状态费用仍保留", "同T +0.136pp；相同质量最多约省3.04%T，低于5%门槛。"],
             ["收益收缩 / 2", "g=μ+ρ(raw g-μ)；global/per-action；内层选ρ", "最终global ρ=0；per-action仅一个ρ≈.0217，其他0。"],
         ],[1.05,2.15,1.8]),
         section("它们测试了什么假说"),
         text("这些改动分别检查旧样本干扰、费用分解不足、线性表达力不足、纠错与破坏相互抵消、状态价值不如动作先验，以及收益估计方差过大。至少在现有开发银行中，单纯加复杂度没有带来可靠的控制前沿提升。"),
         text("工程门槛通常为同Fixed512 token预算至少+2pp，或质量不低于参考且同质量省≥5%T；阶段费用模型则要求wall-time RMSE改善≥5%。32个设置全部未通过；没有启动相应独立GPU确认。", "small"),
         section("严格限制"),
         text("主要在新增256题上做4折，每折64留出/192拟合；部分编码器或费用模型从旧缓存冻结，因此并非整个选择流程完全嵌套。后续对照池逐步变大，各阶段的前沿差不能简单视为因果改进曲线。选中项也不能用开发集表现当新测试结果。", "small"),
         refs(24,25,26,27,28,29))

    d=json.loads((ROOT/"artifacts/stop-gain-lora-20261112/DEVELOPMENT_REPORT.json").read_text())
    points=[[f"{r['price']:g}",f"{r['mc_accuracy']*100:.3f}%",f"{r['mc_full_generated_tokens']:.2f}"] for r in d['operating_points']]
    page("最新 STOP-relative LoRA：实际训练结果", "896题缓存训练；4个832拟合/64留出模型与最终896题模型，均完成4 epochs。",
         text("训练独立控制器的1,216,850个参数；冻结回答LLM。损失改为STOP BCE、各动作BCE、费用Huber、相对STOP收益MSE和多price效用排序。没有新增回答rollout，也没有使用A/B测试标签调节新模型。"),
         fig("latest_development.png"),
         table(["price", "开发MC准确率", "完整tokens/题"],points,[1,2,2],tiny=True),
         text("price0是accuracy-only对照，8个正price为候选。Fixed512开发MC为79.102% / 883.51T；新族在同token预算相对完整312点对照为-3.002pp。收益排序57.35%是565个相关的动作对的排序，不是最终答案准确率。", "small"),
         text("最终见过标签的模型排序为93.63%，但留出仅57.35%；收益MSE为0.05791 vs 0.11850。该差距提示泛化问题，不能用拟合成绩宣称优势。新模型未过门槛、未部署；图中无新实测美元或延迟结果。", "small"),
         refs(30,38))

    page("为什么优势会消失：目前的诊断", "已有证据指向收益信号、长尾费用与选择偏差共同作用，尚不能归因于单一因素。",
         table(["问题", "现有证据", "含义"],[
             ["收益标签方差大", "新256题每动作仅2个配对重复；MC噪声粗估约占收益观测方差57%-97%", "继续前缀级预测很难；不是证明存在不可突破噪声下限。"],
             ["重启既纠错也毁对题", "配对观测中重启修复65次、损害44次；继续512修复64、损害23", "只学习成功率或平均收益容易过度重启。"],
             ["Verify覆盖和信息弱", "当前256前缀：193无检查，61有效真式，2无效；早期大多算式已真", "算术可执行不等于发现全解错误；缺少真正有纠错价值的验证。"],
             ["已选动作的长尾被低估", "B64主重启token上界仅覆盖11/15，成本模式4/9；批次wall上界4/8", "按单动作均值/上界规划仍不能稳健约束实际混批尾部。"],
             ["控制器过保守", "Joint v2与Stage A主配置整批fallback", "可能保持质量却白付控制器开销，不能展示自适应收益。"],
             ["训练拟合不能泛化", "新LoRA拟合排序93.63%，留出57.35%；动作均值OOF排序68.67%更强", "容量增加没有转化为问题级泛化；应先改善标签/目标。"],
         ],[1.05,2.15,1.8]),
         section("开销不是当前唯一主因"),
         text("B64主配置每批编码约0.141秒、规划0.121秒；合计约$0.0063/千题。动作阶段费用约$0.828/千题，Fixed512约$0.525/千题。即使删掉控制器开销，也不足以抵消错误分配到长推理/重启的费用。"),
         section("解释早期好结果时要避免的错误"),
         text("16题训练计时预览、20题pilot、A64局部最佳点都是真实观察；但样本小、开发复用、事后挑点与可达性会放大优势。后续更强baseline、独立B64及保留失败结果，使结论更保守。不能靠删去强对照、缩窄置信区间或美化曲线恢复优势。", "small"),
         refs(13,14,16,19,22,27,28,30,37,38))

    page("在哪里训练、用了多少预算", "回顾实际计算地点；本PDF生成仅使用本机已有数据和CPU。",
         table(["地点 / 硬件", "实际用途"],[
             ["本机 Mac CPU", "早期线性/核价值头、crossfit、32个CPU开发设置、独立重算、表格与科学绘图；非完整LLM GPU训练。"],
             ["GCP us-east4-a / T4 Spot", "20题与30题、GainCost、多预算及资源测量阶段的采样/推理；正式模型为冻结Qwen3-0.6B。"],
             ["GCP asia-southeast1-c / L4 24GB", "batch-aware、Joint v2、LoRA512、Stage A640、Restart-risk640、Advantage896、B64复核及STOP收益LoRA896。"],
             ["E24额外回答模型", "Qwen3-1.7B与4B仅固定策略推理测量；没有相应训练好的跨模型VoC。"],
         ],[1.65,3.35]),
         text("首轮及最新LoRA均为rank8/alpha16、q_proj/v_proj加预测head，约121.7万可训练参数。五份新模型权重均已保存并核验。没有从零训练基础LLM；问答权重始终冻结。", "small"),
         table(["阶段闭账", "累计规划USD", "本阶段allocated秒"],[
             ["E24资源阶段", "31.5533", "历史累计"],
             ["batch-aware独立64题", "41.6603", "见阶段分配明细"],
             ["Joint v2", "51.0778", "30003"],
             ["LoRA128确认", "53.4047", "7288"],
             ["Stage A", "57.3545", "10963"],
             ["Restart-risk", "61.1317", "10398"],
             ["Advantage A64", "66.8414", "16068"],
             ["冻结 B64", "68.9108", "5791"],
             ["STOP收益 LoRA", "69.5919", "1247"],
         ],[2.3,1.4,1.3],tiny=True),
         text("累计是历史保守规划口径，含预留，不是逐阶段金额相加。它不等于Google账单，也不能推出100美元优惠券剩余额度。GPU分配秒含准备/加载/训练/推理，不等于纯训练时长。最新训练本身约1032秒。", "small"),
         text("已验证无运行实例，本轮临时VM、启动盘及镜像已删除。原voc-pilot-001与voc-pilot-search-001停止并保留磁盘，仍可能有存储费。上次核验不是持续监控。", "small"),
         refs(12,14,16,17,19,20,21,22,30,31,35,36))

    page("目前可写的论文结论与下一步", "目标仍是同质量更低资源、同资源更高质量，以及可解释的经验前沿。",
         section("已能支撑的结论"),
         text("我们建立并复核了同前缀反事实动作采样、价值/收益学习、多预算控制、真实批次费用与延迟计量以及三类约束前沿分析。实验显示tokens不充分代表部署费用；重启尾部、异质批次与收益泛化会阻止token优势转化为美元优势。存在局部有利点和明确取舍，但尚无稳健的全面领先结论。"),
         section("此前工作比较还没有完成什么"),
         text("Knowing When to Quit、CoT2-Meta的忠实复现尚未完成。STOP后最终作答也不同于abstention。现有confidence、SelfAssess和固定预算基线不能直接作为与论文方法的优劣结论；不能声称其他研究只看准确率、不考虑计算成本。"),
         text("Training Compute-Optimal Large Language Models的控制变量思路可借鉴，但原研究讨论训练计算、模型规模和训练token数。我们的三个实验是固定质量、固定推理资源和联合前沿；目前尚未得到类似的跨模型缩放定律。", "small"),
         p('论文原文：<link href="https://arxiv.org/abs/2604.18419" color="#008c91">Knowing When to Quit</link> · <link href="https://arxiv.org/abs/2603.28135" color="#008c91">CoT2-Meta</link> · <link href="https://arxiv.org/abs/2203.15556" color="#008c91">Training Compute-Optimal Large Language Models</link>（本报告没有将其跨设置的原论文分数与我们直接相减）。', "source"),
         section("下一轮顺序：先过开发门槛，再开新确认"),
         table(["步骤", "具体实验", "通过条件"],[
             ["1. 稳定收益标签", "128道新开发题 × 5动作 × 4次配对重复；只用可部署因果特征", "动作均值、confidence与question-only均保留，确认状态信息有增益。"],
             ["2. 对齐真实费用", "64题on-policy异质批次校准；分继续/最终回答；重启尾部和fallback均计费", "在质量门槛下稳定降低实际GPU费用及延迟，不只降低预测值。"],
             ["3. 封存64题确认", "冻结模型、price、预算及主要终点后再测新题；前两步失败则停止", "同质量省资源 / 同资源准确率提升，报告区间和可达性。"],
             ["4. 扩展论文证据", "MATH-500、更大独立样本、多seed、多检查点及忠实论文基线", "跨题集和部署条件复现；保留全部负结果。"],
         ],[1.1,2.2,1.7]),
         text("最小下一轮估算：1张24GB L4约5-6小时，额外USD7-8；需另行授权。它不覆盖完整MATH-500、多步控制、跨模型训练或论文级大样本。当前USD70上限内余量约0.41，不启动新GPU。", "small"),
         text("训练是否划算另行报告：若同质量单次推理费用确实减少ΔC>0，才可用 N≈离线训练/标签成本÷ΔC估算摊销请求数。当前无法给出已证实的统一回本次数。", "small"),
         refs(1,4,30,32,33))

    cpus=cpu_rows()
    page("附录A：全部32个CPU设置（1/2）", "*为该方法族按预定训练选择准则选中的配置；不是独立测试赢家。",
         table(["方法/编号", "超参数", "该族评估量", "门槛"],cpus[:21],[1.1,1.85,1.5,.55],tiny=True),
         Spacer(1,9),
         text("同token ΔA以该阶段保留的完整开发对照前沿为参照。阶段费用行显示wall-time RMSE下降百分比，负数表示更差；不能与准确率百分点混用。所有数值来自保存的REPORT.json，未重训。", "small"),
         refs(24,25,26))
    page("附录A：全部32个CPU设置（2/2）", "结果不佳的配置同样保留；禁止把开发调参结果当作新独立评测。",
         table(["方法/编号", "超参数", "该族评估量", "门槛"],cpus[21:],[1.1,1.85,1.5,.55],tiny=True),
         section("补充说明"),
         text("修复/损害族按预定前沿面积选择semantic_full、α=100；α=10的单一同token差较好，但不能解盲后更换选择标准。均值控制保留因果可用的状态费用及STOP概率，并非完全没有状态信息。"),
         text("收益收缩的ρ通过外折内再做3折选择；最终global ρ=0，per-action仅约0.0217的一个系数非零。虽然收缩自身有内折，编码器/父head/物理校准的整个过程仍非完全嵌套。"),
         text("候选之间共用缓存、留出划分和某些冻结组件，不能把32次尝试当作32个独立统计实验。动作排序使用565个相关的无序动作对；不是1130个独立样本。", "small"),
         refs(27,28,29,37))

    page("附录B：A64全部22个实测配置", "Qwen3-0.6B / L4 / batch=8；每个配置64题。GPU费用单位为USD/千题。",
         table(["配置", "准确率%", "完整tokens", "GPU费用", "平均秒"],appendix_rows("A"),[2.2,.7,.8,.7,.6],tiny=True),
         Spacer(1,8),
         text("price0归accuracy-only对照；8个正price是VoC候选，其余14项构成完整baseline池。全部问题与无效答案均保留。最佳观测price=.025不可代替预登记主price=.05。T、费用和时间为本组题集的测量均值。", "small"),
         refs(21,23,34))
    page("附录C：B64全部22个实测配置", "冻结A64模型及所有选择；另一组64道官方test题；不以B64调参。",
         table(["配置", "准确率%", "完整tokens", "GPU费用", "平均秒"],appendix_rows("B"),[2.2,.7,.8,.7,.6],tiny=True),
         Spacer(1,8),
         text("这组是A64优势的独立复核。与A64相同price不保证单调准确率、费用或延迟：不同题目、采样和实际批次行为都会影响结果。全部22项均报告，没有删除更强的固定/置信度对照。", "small"),
         refs(22,34))

    def source_entries(start,end):
        rows=[]
        for i in range(start,end+1):
            label,path=SOURCES[i-1]
            rows.append(p(f'<b>[S{i:02d}] {escape(label)}</b><br/><link href="{URL}{path}" color="#008c91">{escape(path)}</link>',"source"))
        return rows
    page("证据索引（1/2）", "所有仓库链接固定到报告证据快照 c04182a；点击条目可核对详细协议、样本和置信区间。",
         *source_entries(1,19),
         Spacer(1,10),
         text("报告只聚合已完成的阶段，不把规划、失败的算力申请或仅写代码的功能当作测量结果。历史数字按当时协议保留，版本变化和补充分析另作说明。", "small"))
    page("证据索引（2/2）与复现说明", "仓库：kerwinchen021/voc-llm-reasoning · 工作分支：panfeng-jiang。",
         *source_entries(20,38),
         section("如何复现本报告"),
         text("plot_voc_methods_report.py读取A/B测量CSV和最新开发预测，生成三张图；build_voc_methods_report.py核对证据快照与SHA-256，生成本PDF。图2线性规划已重算Fixed512及主配置联合预算的数值。输出旁保存sources.json，包含全部输入哈希、工具版本和PDF哈希。没有新LLM推理、训练或云端费用。", "small"),
         text("范围：2026-11-08至11-12已保存实验。题数、训练题和测试题在不同阶段存在复用，禁止汇总相加推算唯一总样本。金额依据历史闭账而非当前账单；图中混合前沿依赖常驻模型与整批分流假设。", "small"))


def verify_and_manifest():
    inputs={}
    for path in dict.fromkeys([p for _,p in SOURCES]+EXTRA_INPUTS):
        b=(ROOT/path).read_bytes()
        locked=subprocess.run(["git","show",f"{BASE}:{path}"],cwd=ROOT,check=True,capture_output=True).stdout
        if b!=locked:
            raise RuntimeError(f"Evidence differs from locked commit: {path}")
        inputs[path]={"sha256":sha256(b).hexdigest(),"bytes":len(b)}
    result={"title":"VoC 全阶段方法与结果总结", "as_of":"2026-11-12", "evidence_commit":BASE,
            "repository":"https://github.com/kerwinchen021/voc-llm-reasoning", "branch":"panfeng-jiang",
            "input_files":inputs,"figure_numeric_checks":json.loads((TMP/"figure_numeric_checks.json").read_text()),
            "new_cloud_work":False,"new_llm_inference":False,"new_training":False,
            "python":sys.version,"source_scripts":{}}
    import reportlab
    import pypdf
    result["reportlab_version"]=reportlab.Version
    result["pypdf_version"]=pypdf.__version__
    result["primary_literature_checked_2026_11_12"]=[
        "https://arxiv.org/abs/2604.18419",
        "https://arxiv.org/abs/2603.28135",
        "https://arxiv.org/abs/2203.15556",
    ]
    for name in ("plot_voc_methods_report.py","build_voc_methods_report.py"):
        result['source_scripts'][f"scripts/{name}"]=sha256((ROOT/"scripts"/name).read_bytes()).hexdigest()
    return result


def main():
    manifest=verify_and_manifest()
    make_pages()
    assert len(PAGES)==24
    doc=BaseDocTemplate(str(PDF),pagesize=A4,leftMargin=LEFT,rightMargin=RIGHT,topMargin=TOP,bottomMargin=BOTTOM,
                        title="VoC 全阶段方法与结果总结",author="VoC Project / Panfeng Jiang branch",
                        subject="Evidence-based research history and three inference tradeoff experiments")
    frame=Frame(LEFT,BOTTOM,CW,CH,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0,id="page")
    doc.addPageTemplates([PageTemplate(id="default",frames=[frame],onPage=doc_header)])
    flow=[]
    for i,(title,items) in enumerate(PAGES):
        if i:flow.append(PageBreak())
        flow.append(PageBox(title,items))
    doc.build(flow)
    from pypdf import PdfReader
    reader=PdfReader(PDF)
    assert len(reader.pages)==len(PAGES)
    texts=[pg.extract_text() for pg in reader.pages]
    assert all(len(t)>150 for t in texts)
    assert not any('\ufffd' in t for t in texts)
    manifest.update({"pdf_filename":PDF.name,"pdf_sha256":sha256(PDF.read_bytes()).hexdigest(),"pages":len(reader.pages),
                     "page_titles":[title for title,_ in PAGES],"page_text_characters":[len(t) for t in texts]})
    MANIFEST.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    (TMP/"extracted_text.txt").write_text("\n\n".join(f"PAGE {i+1}\n{t}" for i,t in enumerate(texts)))
    print(json.dumps({"pdf":str(PDF),"pages":len(reader.pages),"size_bytes":PDF.stat().st_size,"manifest":str(MANIFEST)},ensure_ascii=False))


if __name__=="__main__":
    main()
