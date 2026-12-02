"""Build the offline VoC catalog and home from local and authenticated exports."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from shutil import copy2
from urllib.parse import urlsplit, urlunsplit
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent.parent
RUNS = PROJECT_ROOT / "runs" / "2026-11-21-mmlupro-485-m5-pro"
PROJECT = "LLM Generative AI / VoC"
TZ = ZoneInfo("America/New_York")
NOTION = "https://app.notion.com/p/"
FIGURE_SITE = "https://reasoning-figure-review-panfeng.brainytetra65.chatgpt.site/"
PAPER_PAGE = NOTION + "41fdffaee8d88143b94ae35a87b7b237"
HISTORY_PAGE = NOTION + "41cdffaee8d8817e9e52e71fb34630ac"
CONFIRMATION_PAGE = NOTION + "420dffaee8d88108b7dffcd18186153b"
PROGRESS_PAGE = NOTION + "418dffaee8d8811a86efdead78870711"
PAPER_RE = re.compile(r"(?<![A-Za-z0-9])v\s*(\d{1,3})(?![0-9])", re.I)
NOTION_PAGE_RE = re.compile(r"([0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})/?$", re.I)
SECRET = re.compile(
    r"(?:\b(?:sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|"
    r"xox[a-z]-[A-Za-z0-9-]{12,}|AKIA[A-Z0-9]{16})\b|"
    r"(?i:\b(?:x-amz-signature|access_token|api_key|password)\s*[:=]\s*[^&\s,]+))"
)
TASK_LABELS = {"ready_for_integration":"已交付待接入", "waiting":"待恢复",
               "running":"进行中", "complete":"已完成"}


def load(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def save(path, value):
    scratch = path.with_suffix(path.suffix + ".next")
    scratch.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def source(name, default=None):
    return load(ROOT / "sources" / name, default)


def timestamp(value):
    if not value or not isinstance(value, str) or not re.match(r"^\d{4}-\d\d-\d\d[T ]\d\d:", value):
        return None
    try:
        instant = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if instant.tzinfo is None:
        return None
    return instant.astimezone(TZ).isoformat(timespec="seconds")


def day(value):
    if not value or not isinstance(value, str):
        return None
    match = re.match(r"^\d{4}-\d{2}-\d{2}", value)
    return match[0] if match else None


def modified(path):
    return datetime.fromtimestamp(path.stat().st_mtime, TZ).isoformat(timespec="seconds")


def clean(value, limit=1000):
    if not value:
        return None
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(value))
    text = re.sub(r"(https?://[^\s<>\"?]+)\?[^\s<>\"]+", r"\1", text)
    text = SECRET.sub("[已省略认证信息]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit] if text else None


def url(value):
    if not value:
        return None
    link = urlsplit(value)
    if link.scheme != "https" or not link.hostname or link.username or link.password:
        return None
    path = link.path or "/"
    if SECRET.search(path):
        return None
    if link.hostname in {"app.notion.com", "notion.so", "www.notion.so"}:
        match = NOTION_PAGE_RE.search(path)
        return NOTION + match[1].replace("-", "").lower() if match else None
    allowed = {"github.com", "reasoning-figure-review-panfeng.brainytetra65.chatgpt.site"}
    if link.hostname not in allowed:
        return None
    return urlunsplit(("https", link.hostname, path, "", ""))


def digest(path):
    with path.open("rb") as handle:
        h = sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def key(value):
    return re.sub(r"[^a-z0-9-]+", "-", str(value).casefold()).strip("-")


def copied(path, category, name=None):
    if not path or not path.is_file():
        return None
    checksum = digest(path)
    dest = ROOT / "assets" / category / (name or path.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and digest(dest) != checksum:
        dest = dest.with_name(dest.stem + "-" + checksum[:12] + dest.suffix)
    if not dest.exists():
        copy2(path, dest)
        dest.chmod(0o600)
    return {"localPath": dest.relative_to(ROOT).as_posix(), "sha256": checksum,
            "updatedAt": modified(path)}


def local_file(path):
    if not path:
        return None
    subpath = Path(path)
    if subpath.is_absolute() or ".." in subpath.parts or subpath.parts[0] != "assets":
        return None
    dest = ROOT / subpath
    if not dest.is_file() or not dest.resolve().is_relative_to(ROOT.resolve()):
        return None
    return subpath.as_posix()


def entry(identity, title, kind, **kwargs):
    result = {"project": PROJECT, "id": identity, "title": clean(title),
              "kind": kind, "summary": None, "publishedAt": None, "updatedAt": None,
              "firstSeenAt": None, "publishedDate": None, "firstSeenDate": None,
              "dateBasis": None, "status": "historical", "resultSummary": None,
              "localPath": None, "sourceUrl": None, "versions": []}
    result.update(kwargs)
    result["availability"] = "offline" if result["localPath"] else (
        "source_only" if result["sourceUrl"] else "metadata_only"
    )
    return result


def documents(items):
    rows = defaultdict(list)
    aliases = defaultdict(list)
    for name in ("paper-verified-downloads.json", "paper-extra-downloads.json"):
        for a in source(name, []):
            if local_file(a.get("localPath")):
                rows[url(a["sourceUrl"])].append(a)
    for name in ("paper-notion-metadata.json", "paper-extra-metadata.json"):
        for page in source(name, []):
            match = PAPER_RE.search(page.get("title", ""))
            if match:
                aliases[int(match[1])].append(page)
    for version, pages in sorted(aliases.items()):
        attachments = []
        seen = set()
        for page in pages:
            for a in rows[url(page["url"])]:
                if a.get("sha256") in seen:
                    continue
                seen.add(a["sha256"])
                short = "精简稿" if "20p" in a["filename"] else "历史稿件"
                attachments.append({"version": short or f"v{version}", "title": a["filename"],
                                    "localPath": a["localPath"], "sha256": a["sha256"],
                                    "sourceUrl": url(a["sourceUrl"])})
        attachments.sort(key=lambda a: (a["version"] != "精简稿", a["title"]))
        root = next((p for p in pages if url(p["url"]) == PAPER_PAGE), pages[0])
        if version == 75:
            compressed = copied(PROJECT_ROOT / "output" / "pdf" /
                                "compute-optimal-stochastic-metareasoning-20p-source.zip", "paper-source")
            if compressed:
                attachments.append({"version": "精简稿 · 可编辑源码", **compressed, "sourceUrl": PAPER_PAGE})
        stamp = root.get("date")
        first_seen_at = timestamp(root.get("firstSeenAt"))
        if not first_seen_at and root.get("date") and root.get("time") and root.get("zone") == str(TZ):
            try:
                first_seen_at = timestamp(datetime.fromisoformat(root["date"] + "T" + root["time"])
                                          .replace(tzinfo=TZ).isoformat())
            except ValueError:
                pass
        items.append(entry(f"voc-paper-v{version:02}", root["title"], "paper",
                           summary=f"Compute-Optimal Stochastic Metareasoning · v{version}",
                           resultSummary=clean(root.get("resultExcerpt"),420),
                           publishedDate="2026-11-21" if version==75 else None,
                           firstSeenAt=first_seen_at, firstSeenDate=day(stamp),
                           updatedAt=timestamp(root.get("updatedAt")),
                           dateBasis="Notion 版本索引和页面编辑时间",
                           sourceUrl=url(root["url"]), localPath=attachments[0]["localPath"] if attachments else None,
                           status="current_manuscript" if version==75 else "historical",
                           versions=attachments, revision=version,
                           alternateSources=sorted({url(p["url"]) for p in pages if url(p["url"])!=url(root["url"])} - {None})))
    return set(aliases)


def experiments(items):
    by_url={}
    rows=[*source("notion-history-canonical.json", []), *source("notion-latest-development.json", [])]
    for row in rows:
        location = url(row.get("url"))
        if not location or location in by_url:
            continue
        identity = "voc-result-" + location.rsplit("/",1)[-1].replace("-","")
        study = {
            "model": clean(row.get("预训练模型")), "dataset": clean(row.get("评估数据集")),
            "questions": row.get("评估题数"), "baseline": clean(row.get("比较基线")),
            "baselineAccuracyPct": row.get("基线准确率 (%)"), "accuracyPct": row.get("准确率 (%)"),
            "accuracyDeltaPp": row.get("准确率提升 (pp)"), "generatedTokensPerQuestion": row.get("完整 token/题"),
            "baselineGeneratedTokensPerQuestion": row.get("基线 token/题"), "generatedSavingPct": row.get("Token 节省 (%)"),
            "generatedForecastWapePct": row.get("成本预测 WAPE (%)"),
            "originalEvidence": url(row.get("原始证据")),
        }
        display = clean(row.get("稳定性与门槛") or row.get("选择说明"),500)
        version_key=clean(row.get("版本键"))
        run_name=version_key.removeprefix("voc-dev-") if version_key and version_key.startswith("voc-dev-mmlupro-") else None
        artifact=None
        versions=[]
        if run_name and key(run_name)==run_name:
            run=RUNS/run_name
            audit_path=run/"AUDIT.json"
            if not audit_path.is_file():
                full=run/"full_development"/"AUDIT.json"
                audit_path=full if full.is_file() else run/"paired_probe"/"AUDIT.json"
            artifact=copied(audit_path,"audits",run_name+".json")
            if artifact:
                versions.append({"version":"本机审计",**artifact})
            if run_name=="mmlupro-short-finalizer-adapter-development":
                for name,label in (("TRAINING_DATA_AUDIT.json","数据审计"),("TRAINING_AUDIT.json","训练审计"),
                                   ("paired_probe/FALLBACK_REPLAY.json","按题留折回退重放")):
                    appendix=copied(run/name,"audits",run_name+"-"+Path(name).name)
                    if appendix:
                        versions.append({"version":label,**appendix})
            if run_name=="mmlupro-short-finalizer-preference-development":
                for name,label in (("DATA_AUDIT.json","配对样本审计"),("TRAINING_AUDIT.json","配对训练审计"),
                                   ("paired_probe/AUDIT.json","128 题配对对照"),
                                   ("full_development/FALLBACK_DEVELOPMENT.json","按批组留折回退重放")):
                    appendix=copied(run/name,"audits",run_name+"-"+label+".json")
                    if appendix:
                        versions.append({"version":label,**appendix})
            identity="voc-local-run-"+run_name
        new = entry(identity, row["日期 / 版本"], "experiment",
                    summary=clean(row.get("评估数据集"),300),
                    firstSeenDate=day(row.get("date:日期:start")),
                    firstSeenAt=timestamp(row.get("createdTime")),
                    updatedAt=timestamp(row.get("updatedAt")),
                    dateBasis="Notion 历史表记录日期、页面创建和编辑时间",
                    lastVerifiedDate=day(row.get("date:最近核验:start")),
                    sourceUrl=location, status="development" if run_name else "historical",
                    resultSummary=display, metrics=study,
                    localPath=artifact["localPath"] if artifact else None,
                    versions=versions,
                    recordType=row.get("记录类型"), versionKey=version_key,
                    paperLabel=clean(row.get("论文版本")))
        items.append(new)
        by_url[location]=new
    recent = by_url.get(CONFIRMATION_PAGE)
    audit = copied(RUNS/"mmlupro-477-route-confirmation"/"mmlupro-477-route-audit.zip","audits")
    if recent and audit:
        recent.update(localPath=audit["localPath"],availability="offline",status="verified_independent")
        recent["versions"].append({"version":"双种子在线审计","localPath":audit["localPath"],
                                   "sha256":audit["sha256"],"sourceUrl":CONFIRMATION_PAGE})
    return recent


def reports(items, extracted, handoff):
    folder=ROOT/"assets"/"reports"
    folder.mkdir(parents=True,exist_ok=True)
    inputs=[]
    if extracted and (extracted/"reports").is_dir():
        inputs.extend(sorted((extracted/"reports").glob("*.md")))
    if handoff and (handoff/"06-Published-evidence").is_dir():
        inputs.extend(sorted((handoff/"06-Published-evidence").glob("P*.md")))
    for file in inputs:
        target = folder/file.name
        if not target.exists():
            text = file.read_text(encoding="utf-8",errors="replace")
            text = SECRET.sub("[已省略认证信息]", text)
            text = re.sub(r"(https?://[^\s<>\"?]+)\?[^\s<>\"]+", r"\1", text)
            target.write_text(text,encoding="utf-8")
            os.utime(target,(file.stat().st_atime,file.stat().st_mtime))
    for file in sorted(folder.glob("*.md")):
        lines=file.read_text(encoding="utf-8").splitlines()
        title=next((l.lstrip("# ").strip() for l in lines if l.startswith("# ")),file.stem.replace("_"," "))
        note=next((l.strip() for l in lines[1:] if len(l.strip())>30 and not l.startswith(("#","|","[","<"))),None)
        ref=file.relative_to(ROOT).as_posix()
        items.append(entry("voc-report-"+key(file.stem),title,"report",
                           summary=clean(note,350),updatedAt=modified(file),localPath=ref,
                           dateBasis="归档原文件修改时间",versions=[{"version":"归档副本","localPath":ref,"sha256":digest(file)}]))


def figures(items, manuscript, handoff):
    manifest=source("figure-metadata.json",{}).get("figures",[])
    recovery=source("exact-archive-figure-receipts.json",{})
    review_pages=defaultdict(list)
    for page in source("figure-notion-pages.json",[]):
        if page.get("n"):
            review_pages[page["n"]].append(page)
    manual=ROOT/"assets"/"figures"/"manual"
    render_roots=[p for p in (manual, (manuscript/"figures") if manuscript else None,
                              (handoff/"06-Published-evidence") if handoff else None) if p and p.is_dir()]
    rank={}
    for folder in render_roots:
        for file in sorted(folder.glob("*")):
            if file.suffix.lower() in (".pdf",".png",".svg") and file.is_file():
                rank.setdefault(digest(file),file)
    consumed=set()
    for fig in manifest:
        variants=[]
        for label,k in (("当前图像","sha256"),("当前矢量图","pdf_sha256"),
                         ("旧版图像","previous_sha256"),("旧版矢量图","previous_pdf_sha256")):
            h=fig.get(k)
            if not h:
                continue
            available=recovery.get(h,{})
            path=local_file(available.get("path"))
            if path:
                if digest(ROOT/path)!=h:
                    raise ValueError(f"Figure digest discrepancy for {fig['id']}")
                item={"localPath":path,"sha256":h}
            elif h in rank:
                asset=rank[h]
                item=copied(asset,"figures",f"{fig['id']}-{h[:12]}{asset.suffix.lower()}")
            else:
                item={"localPath":None,"sha256":h}
            if item["localPath"]:
                consumed.add(h)
            variants.append({"version":label,"sourceUrl":url(available.get("sourceUrl")) or FIGURE_SITE,**item})
        present=next((v["localPath"] for v in variants if v["version"].startswith("当前") and v["localPath"]),None)
        preview=present if present and Path(present).suffix==".png" else local_file("assets/previews/"+fig["id"]+"-thumbnail.png")
        if preview and present:
            if preview!=present:
                variants.append({"version":"首页缩略图","localPath":preview,"sha256":digest(ROOT/preview),
                                 "derivedFromLocalPath":present})
        evidence_path=local_file(recovery.get(fig.get("source_data"),{}).get("path"))
        if evidence_path:
            variants.append({"version":"绘图数据","localPath":evidence_path,"sha256":digest(ROOT/evidence_path)})
        used_hashes={v.get("sha256") for v in variants}
        for prior in fig.get("versions",[]):
            sha=prior.get("sha256")
            record=recovery.get(sha,{})
            local=local_file(record.get("path"))
            if not sha or sha in used_hashes or not local:
                continue
            if digest(ROOT/local)!=sha:
                raise ValueError(f"Historical figure digest discrepancy for {fig['id']}")
            variants.append({"version":prior.get("version") or "历史评审版本","localPath":local,"sha256":sha})
            used_hashes.add(sha)
        sources=review_pages[fig["number"]]
        review_dates=[d for p in sources for d in p.get("dates",[]) if day(d.get("date"))]
        earliest=min((d["date"] for d in review_dates),default=None)
        review_first_at=None
        for date in review_dates:
            if date["date"]==earliest and date.get("time") and date.get("zone")==str(TZ):
                try:
                    stamp=datetime.fromisoformat(date["date"]+"T"+date["time"]).replace(tzinfo=TZ).isoformat()
                    review_first_at=min(stamp,review_first_at) if review_first_at else stamp
                except ValueError:
                    continue
        review_times=[timestamp(p.get("lastEdited")) for p in sources if timestamp(p.get("lastEdited"))]
        for field in ("candidate_published_at","guide_published_at"):
            if published:=timestamp(fig.get(field)):
                review_times.append(published)
        approval_urls=sorted({url(p.get("url")) for p in sources}-{None})
        items.append(entry("voc-"+fig["id"],fig["title"],"figure",
                           summary=clean(fig.get("short") or fig.get("purpose"),330),
                           resultSummary=clean(fig.get("evidence"),450), sourceUrl=FIGURE_SITE+"#"+fig["id"],
                           status="review_candidate", localPath=present, previewPath=preview, figureNumber=fig["number"],
                           versions=variants, reviewVersion=clean(fig.get("version")),
                           firstSeenDate=earliest, firstSeenAt=review_first_at,
                           updatedAt=max(review_times,default=None),
                           alternateSources=approval_urls,
                           dateBasis="最早已知的 Notion 评审日期和近期记录编辑" if sources else None))
    for h,file in sorted(rank.items(),key=lambda x:x[1].name):
        if h in consumed or "manuscript" in file.name or "metareasoning" in file.name:
            continue
        stem=re.sub(r"-[0-9a-f]{10}$","",file.stem) if file.parent==manual else file.stem
        asset=copied(file,"figures/manual",file.name if file.parent==manual else f"{stem}-{h[:10]}{file.suffix}")
        if asset:
            items.append(entry("voc-local-figure-"+h[:16],stem.replace("_"," ").replace("-"," "),
                               "figure",summary="交接稿附带的离线图表文件。",status="historical",
                               updatedAt=asset["updatedAt"],localPath=asset["localPath"],
                               dateBasis="交接原文件修改时间",versions=[{"version":"交接副本",**asset}]))
    site = source("figure-site-versions.json",{})
    if site:
        versions=[]
        for v in site["versions"]:
            edited=timestamp(v.get("deploymentUpdatedAt"))
            versions.append({"version":str(v["version"]),"sourceUrl":FIGURE_SITE,
                             "publishedAt":edited if v.get("deploymentType")=="publish" and v.get("deploymentStatus")=="succeeded" else None,
                             "updatedAt":edited,"localPath":None,"hasProviderArchive":v.get("hasProviderArchive"),
                             "sourceCommit":v.get("commitSha"),
                             "dateBasis":"提供商发布状态最近更新时间"})
        dates=sorted(v["publishedAt"] for v in versions if v["publishedAt"])
        items.append(entry("voc-review-web-history",site["title"],"website",
                           summary="私有图表评审站的发布版本历史。",
                           dateBasis="站点创建记录与发布部署更新时间",
                           firstSeenAt=timestamp(site.get("siteCreatedAt")),
                           publishedAt=dates[0] if dates else None,updatedAt=timestamp(site.get("siteUpdatedAt")),
                           sourceUrl=FIGURE_SITE,status="owner_access",versions=versions))


def metal_fusion_progress(path):
    manifest=load(path/"metal"/"manifest.json",{})
    report=load(path/"metal"/"RECONCILED.json",{})
    update=timestamp(manifest.get("updated"))
    if manifest.get("status")=="complete" and report.get("complete") and report.get("receipts")==manifest.get("receipts"):
        rows=[report["by_seed"][str(k)] for k in (103303,103307)]
        hits="／".join(str(row["arms"]["fusion112"]["correct"]) for row in rows)
        controls="／".join(str(row["arms"]["original70"]["correct"]) for row in rows)
        gate="两个种子均达到开发门槛" if report["all_seed_gate_pass"] else "未达到双种子开发门槛"
        summary=f"Metal 实测新开发题 96 道，两种子答对 {hits} 题，Original70 答对 {controls} 题。{gate}，已复判 {report['regraded_outputs']} 个输出。"
        return summary,"complete",update
    states=manifest.get("states",0)
    status=manifest.get("status")
    if status=="running":
        return f"Metal 正在同批实测三策略，已写入 {states}／192 个题目与种子状态。","running",update
    if status=="complete":
        return f"Metal 已采集 {states}／192 个状态，等待复判。","waiting",update
    return f"Metal 已保留 {states}／192 个状态，三种策略分别记账。","waiting",update


def direct_fallback_progress(path):
    status_file=path/"metal"/"manifest.json"
    state=load(status_file,{})
    if not state:
        return None
    report_file=status_file.with_name("RECONCILED.json")
    report=load(report_file,{})
    count=len(state["receipts"])*8
    if state["status"]=="complete" and report.get("receipt_hashes")==state["receipts"]:
        stats=report["by_seed"]
        wins="／".join(str(stats[x]["arms"]["direct_box_fallback"]["correct"]) for x in ("103303","103307"))
        controls="／".join(str(stats[x]["arms"]["original70"]["correct"]) for x in ("103303","103307"))
        verdict="两个种子均达到开发门槛。" if report["pass_both_seeds"] else "未过双种子开发门槛。"
        savings="／".join(f'{stats[x]["generated_saving_pct"]:.2f}%' for x in ("103303","103307"))
        summary=f"另 96 道开发题在同机完成 384 份输出并逐题复判。候选答对 {wins}，Original70 答对 {controls}，生成 token 节省 {savings}。{verdict}"
        probe_file=report_file.with_name("PREFIX_CONTINUATION_VALUE.json")
        probe=load(probe_file,{})
        if probe.get("transfer"):
            counts="／".join(str(probe["transfer"][seed]["correct"]) for seed in ("103303","103307"))
            return summary+f"后续按继续计算收益选动作，在相同开发题的轨迹回放中答对 {counts}。","complete",modified(probe_file)
        return summary,"complete",modified(report_file)
    if state["status"]=="complete":
        return "同机完成 384 个输出，正在独立复判。","waiting",modified(status_file)
    return f"Metal 正在运行冻结的两策略同机对照，已取回 {count}／192 个题目与种子状态。","running",modified(status_file)


def local_results(items):
    curated={
        "mathbench-v60-confirmation":("MathBench · 257 题 v60 独立复验","两种子准确率持平和下降 5.06 个百分点，生成 token −63.87%、总 token −39.50%、耗时 −82.67%。","verified_independent"),
        "mmlupro-477-full-batch-development":("MMLU-Pro · 477 题同批组短路径开发","两种子生成节省 56.19%、57.68%，准确率下降 0.42、5.66 个百分点。该批已用于开发。","development"),
        "mmlupro-budget-split-development":("同上限的原生推理与终答分配","128 题开发，三个重分配方案均未达到双种子目标。","development"),
        "mmlupro-deferred-options-development":("把原选项移到终答阶段","128 题开发，相对 v60 一种子持平，另一种子多答对 3 道，生成节省约 47%。","development"),
        "mmlupro-prefix-sampling-development":("原生推理前缀采样温度","128 题开发，0、0.25、0.40 均未同时达到准确率和生成目标。","development"),
        "mmlupro-formula-domain-development":("477 题精确算式与短计划开发","两个种子生成节省超过 50%，最优留折方案仍下降 1.47 和 7.13 个百分点。","development"),
        "mmlupro-native-readout-development":("128 题单阶段推理与数值读出","320-token 组两种子生成减少 56.55% 和 58.71%，准确率下降 15.62 和 12.50 个百分点。","development"),
        "mmlupro-numeric-projection-development":("477 题近似数值改选","按题留折后两种子准确率下降 0.63 和 5.03 个百分点，省生成 56.19%、57.69%。读出输入分别少提交 85,899 和 92,486 个。","development"),
        "mmlupro-preference-latent-router-development":("477 题冻结表征预路由","留折后准确率下降 4.40、3.56 个百分点，生成节省 54.15%、54.60%。问题表征新增约 84,313 个提交输入 token。","development"),
        "mmlupro-latent-router-development":("477 题冻结模型与原 Q · 题面表征决策","两个种子留折准确率 +1.05、−3.56 个百分点，生成节省 51.29%、51.56%。","development"),
        "mmlupro-frozen-q-routing-development":("477 题冻结 Original70 Q · 64-token 路由","加上五头分歧后的留折准确率 −0.84、−5.45 个百分点，生成节省 53.50%、55.18%。","development"),
        "mmlupro-bounded-correction-development":("477 题冻结模型 · 短复核与短重启","留折准确率 −0.42、−5.24 个百分点，生成节省 56.02%、57.55%。两个种子的候选调用共 1,908 次。","development"),
        "mmlupro-retrieved-example-development":("128 题冻结模型 · 相关历史算例","两个种子相对 Original70 的准确率分别下降 6.25 个百分点和持平，生成节省 58.59%、58.66%，总 token 节省 2.81%、4.46%。","development"),
        "mmlupro-front-choice-development":("128 题冻结模型 · 从题面使用选项标签","保留作者选项的带推理版本两种子准确率下降 15.63、14.84 个百分点，生成节省 71.10%、69.00%。","development"),
        "mmlupro-original-q-checkpoints-development":("477 题 · Original70 保持原动作的提前读出","两种子按批组留折的准确率下降 0.84、5.66 个百分点，生成节省 55.32%、55.63%，总 token 节省 27.96%、27.53%。","development"),
        "mmlupro-draft-actions-development":("477 题 · v60 截断后续写与初答复核","触及上限时续写，两种子准确率变化 +1.26、−3.56 个百分点，生成节省 51.42%、52.65%，总 token 节省 23.82%、24.27%。","development"),
        "mmlupro-uncapped-judge-development":("477 题 · 未截断初答的成对裁判","核验 613 个数值分歧。允许裁判的留折策略准确率变化 +1.05、−3.77 个百分点，生成节省 51.01%、52.31%。","development"),
        "mmlupro-exact-correction-development":("477 题 · 精确算式纠错","两条动作各实测 669 次，分别得到 59、39 份唯一匹配选项的算式；留折选择未增加净正确数。","development"),
        "mmlupro-exact-no-example-development":("477 题 · 数字示例配对消融","669 对同种子请求。去掉示例后复用示例数字的失败从 205 次降至 2 次，可执行且匹配选项的算式从 59 份降至 5 份。","development"),
        "mmlupro-grounded-decode-development":("477 题 · 受约束算式解码","两分支各 669 次请求，可执行算式 602 和 655 份。按批组留折时没有提升准确率。","development"),
        "mmlupro-exact-witness-development":("477 题 · 短算式与选项可达性","双种子留折各净增 1 道正确，生成节省 51.40%、52.63%。第二个种子仍差 17 道正确。","development"),
        "mmlupro-short-confidence-development":("477 题 · 短答 token 置信度","正确性 AUC 0.776→0.794，留折纠错正确数仍为 191／170。实机抽查 32 个短答，token 全部一致。","development"),
        "mmlupro-two-stage-correction-development":("477 题 · 分阶段触发纠错与改答","直接接受的留折正确数 192／172。学习改答门槛后为 188／169，裁判版本为 188／170。","development"),
        "mmlupro-factorized-routing-development":("477 题 · 纠错收益和风险分别建模","同一成本和留折口径，直接净收益为 192／172 题，风险拆分为 189／171 或 189／170 题。","development"),
        "mmlupro-blind-restart-development":("477 题 · 隐藏选项的独立求值","681 次实测。第二个种子新增 39 个旧动作无法挽回的状态，合并后留折正确数为 189／172。","development"),
        "mmlupro-blind-checkpoint-development":("477 题 · 112-token 检查点和预算分配","检查点留折为 191／171。开放跳过截断续写后为 185／167，生成节省 52.01%／53.56%。","development"),
        "mmlupro-budget-frontier-live":("477 题 · 额外固定首答预算实测","新增三档共 2,862 次实测。512 档两种子答对 189／178，生成节省 53.06%／54.59%，含输入总 token 节省 33.21%／32.11%。","development"),
        "mmlupro-cap512-continuation-development":("477 题 · 512 档截断后续写与读出","302 次续写，留折答对 193／183，节省生成 51.40%／52.95%，第二个种子差 6 题。","development"),
        "mmlupro-cap512-joint-routing-development":("477 题 · 截断和未截断共享纠错预算","联合动作的留折结果为 190／180，低于单用 512 档截断续写；事后选分支可达 262／259。","development"),
        "mmlupro-cap512-residual-routing-development":("477 题 · 保持续写并单独使用剩余预算","固定截断续写规则后，额外独立纠错的留折正确数为 194／183，生成节省 50.94%／52.62%。","development"),
        "mmlupro-cap512-absolute-verifier-development":("477 题 · 独立数值核验","1,663 个物理核验请求，初答正确性 AUC 0.517／0.493。","development"),
        "mmlupro-cap512-verified-routing-development":("477 题 · 核验分数与两动作对照","两动作对照为 194／184，生成节省 50.94%／52.54%。用核验分数改答时结果为 195／183。","development"),
        "mmlupro-cap512-semantic-routing-development":("477 题 · 按题面语义选择独立纠错","语义和初答特征的留折结果为 195／184，生成节省 51.14%／52.63%。","development"),
        "mmlupro-cap512-complete-retry-panel-development":("477 题 · 补齐 512 档独立纠错覆盖","补齐 122 个新增状态后，保留续写的两动作留折结果为 194／184，生成节省 51.05%／52.60%。","development"),
        "mmlupro-cap512-prefix-recovery-development":("477 题 · 复用较早的首答检查点","共享首答 token 逐条相同。加入两种独立纠错后为 193／183，含输入总 token 节省 27.69%／27.78%。","development"),
        "mmlupro-cap512-retry-risk-development":("477 题 · 分开估计纠错和退化","条件风险留折为 192／185，生成节省 50.99%／52.43%。第二个种子差 4 题。","development"),
        "mmlupro-cap512-long-resume-development":("477 题 · 截断初答的额外 512-token 续写","151 次长续写实测，双阶段条件风险留折答对 194／187，生成节省 50.77%／52.17%。","development"),
        "mmlupro-cap512-budget-allocation-development":("477 题 · 按预测 token 分配纠错预算","固定截断续写规则后，留折答对 192／184，生成节省 50.60%／52.04%。","development"),
        "mmlupro-cap512-frozen-gate-development":("477 题 · 可运行留折路由","导出五折权重，954 个动作全部复现。两种子策略 CPU 用时 1.32／1.38 秒。","development"),
        "mmlupro-cap512-pooled-risk-development":("477 题 · 续写动作共享风险参数","留折答对 193／188，生成节省 50.56%／52.05%，含输入总 token 节省 32.39%／32.10%。","development"),
        "mmlupro-cap512-native-retry-development":("477 题 · 复用原生前缀重采样","803 次实测，0 错误；新菜单留折答对 194／187，未增加净正确数。","development"),
        "mmlupro-cap512-pooled-risk-native-development":("477 题 · 共享风险与原生短采样","留折答对 193／188，生成节省 50.56%／52.01%。","development"),
        "mmlupro-cap512-agreement-routing-development":("477 题 · 两次独立求值一致才改答","803 对真实续写响应；开放双求解动作后留折未选用，作为唯一纠错动作时为 194／186。","development"),
        "mmlupro-cap512-draft-evidence-development":("477 题 · 截断答稿的算式与候选特征","从未经恢复的答稿提取算式和选项一致性特征，留折答对 193／184。","development"),
        "mmlupro-cap512-risk-ensemble-development":("477 题 · 等权组合续写风险估计","合并共享与独立风险预测，留折答对 193／185。","development"),
        "mmlupro-cap512-pooled-freeze-development":("477 题 · 共享风险策略权重","954 个留折动作逐项复现。全开发权重已导出，独立验收入口仍关闭。","development"),
        "mmlupro-cap512-paired-risk-development":("477 题 · 从同答稿的动作对学习价值","先预测正误分歧再估计胜出方向，留折答对 191／186。","development"),
        "mmlupro-cap512-retry-acceptance-development":("477 题 · 生成后决定是否采纳短纠错","固定已选请求。生成后采纳规则没有改变留折采用决定，答对 193／188。","development"),
        "mmlupro-cap512-live-gate-development":("477 题 · 两阶段风险路由在线复跑","954 个已核验状态。在线答对 194／187，生成节省 50.79%／52.16%，实测 1.027／1.108 秒每题。","development"),
        "mmlupro-cap512-raw-readout-development":("477 题 · 截断答稿直接读出","151 次物理读出。重新训练后留折答对 193／189，生成节省 50.04%／51.63%，两个开发种子均达到门槛。","development"),
        "mmlupro-cap512-raw-freeze-development":("477 题 · 达到开发门槛的冻结策略","954 个留折动作逐项核对，全开发拟合导出单套策略。","development"),
        "mmlupro-cap512-forecast-development":("477 题 · 截断时点的生成成本预测","151 个截断开发状态。完整生成量 WAPE 为 11.97%／11.76%，剩余生成量 WAPE 为 53.21%／59.00%。","development"),
        "mmlupro-cap512-planning-margin-development":("477 题 · 缩短续写与预算预留","续写上限 224 token 时，留折答对 192／186，生成节省 51.00%／52.31%。","development"),
        "mmlupro-cap512-long-quota-development":("477 题 · 同种子批内长续写限额","每小批最多一次额外 512-token 续写，长续写从 72 次减到 60 次，留折答对 192／189，生成节省 50.37%／51.69%。","development"),
        "mmlupro-cap512-postreadout-resume-development":("477 题 · 读出后决定是否续写","先读出，再用得分差和答稿证据选择续写，留折答对 193／188，生成节省 50.49%／52.01%，含输入总 token 节省 32.66%／31.95%。","development"),
        "mmlupro-initial-cap-checkpoint-477-development":("477 题 · 384-token 选档检查点","留折两种方式均维持 512 首答上限，答对 189／178。在 50% 生成预算下按事后答案只选 384 或 512 的上限为 196／181。","development"),
        "mmlupro-cap-action-budget-floor-development":("477 题 · 联合动作的成本下限","已知动作正误时，开放 384 恢复可将满足准确率门槛的最小生成量再降 12,213／11,115 个 token。最小总 token 的改善较小。","development"),
        "mmlupro-cap-checkpoint-routing-development":("477 题 · 384 到 512 联合路由留折","标准预算下保留原 512 决策。收紧训练内预算后早停 37／45 次，留折答对从 193／189 降到 191／181。","development"),
        "mmlupro-cap512-transfer-routing-development":("485 题 · 两档首答的本机配对补测","970 个状态，0 个运行错误。固定 384 答对 121／121，生成节省 54.39%／55.98%。固定 512 生成节省 46.94%／48.70%。","development"),
        "mmlupro-initial-cap-485-cost-development":("485 题 · 首答与恢复成本拆分","512 相比 384 分别多生成 62.20／63.01 token 每题，含输入总量增 58.04／5.69 token 每题。","development"),
        "mmlupro-cap512-frozen-485-stress-development":("485 题 · 原冻结策略的跨题集回放","原 477 题冻结策略迁移到 485 题触发 154／145 次长续写，生成节省 34.85%／38.03%。","development"),
        "mmlupro-cap384-raw-readout-477-development":("477 题 · 384 截断处直接读出","273 次实测读出，逐题正误与原固定 384 一致。含输入总 token 节省 38.79%／40.34%。","development"),
        "mmlupro-cap384-raw-readout-485-development":("485 题 · 384 截断处直接读出","527 次实测读出，逐题正误与原固定 384 一致。生成节省 54.73%／56.31%，含输入总 token 节省 23.73%／26.87%。","development"),
        "mmlupro-mixed-action-headroom-development":("485／477 题 · 共同动作的预算空间","477 的第二种子在 112／224／512 续写限额下，事后最多答对 186／189／193 题。","development"),
        "mmlupro-mixed-short-route-development":("485／477 题 · 短续写的联合留折","224 上限时两批分别答对 128／126 与 188／173，四个种子都达到生成节省门槛。","development"),
        "mmlupro-cap384-blind-recourse-development":("477 题 · 截断后的短独立求解","273 次实测，0 个运行错误。两个种子新增 9／7 个原动作无法纠正的状态。","development"),
        "mmlupro-cap384-blind-acceptance-development":("477 题 · 固定求解请求后的改答上限","224 档的第二个种子，在当前 32 次请求下，即使事后只采用正确改答也最多答对 166 题。","development"),
        "mmlupro-batch-pressure-route-development":("485／477 题 · 批内截断比例与续写限额","224 档加入批内比例与限额后，两批分别答对 124／126 与 190／174。","development"),
        "mmlupro-cap384-proposal-verification-development":("477 题 · 按截断答稿的候选数值短复核","实测 273 次，复核结果有 257 次重复初次读出。两种子改对 1／2 题，改错 0／0 题。留折路由未选用。","development"),
        "mmlupro-cap320-early-routing-development":("477 题 · 320-token 提前选档","从同一原生前缀提前选档。留折答对 191／181，生成节省 51.38%／53.00%，第二种子差 8 题。","development"),
        "mmlupro-cap320-raw-readout-477-development":("477 题 · 320 截断处直接读出","372 次实测逐题保持固定 320 档正误，两个种子少提交 113,166／109,677 个输入 token。","development"),
        "mmlupro-cap320-raw-readout-485-development":("485 题 · 320 截断处直接读出","623 次实测，970 个状态均复审通过。两个种子答对 114／117，生成节省 59.18%／60.64%。","development"),
        "mmlupro-cap320-measured-routing-development":("477／485 题 · 320 实测读出的留折路由","比较读出前选档和先付费读出后选档，账本涵盖拒绝读出的输入及生成。","development"),
        "mmlupro-cap320-paced-risk-development":("477／485 题 · 320 截断的条件风险和批内预算","联合留折条件风险模型答对 485 题 130／132 和 477 题 193／177，四个种子生成节省超过 50%。","development"),
        "mmlupro-cap320-deferred-routing-development":("477／485 题 · 延后决定续写长度","在 320 选择停或继续，观察 512 答稿后再选续写。仅用 477 训练时留折答对 191／182。","development"),
        "mmlupro-original70-budget-forecast-development":("477／485 题 · Original70 的生成预算预测","跨批题迁移时，320 答稿预测的批次级 WAPE 为 18.34%–22.99%，四个种子总量均高估。","development"),
        "mmlupro-cap512-mid-resume-development":("477 题 · 从 512 截断答稿追加 320 token","151 次实测，0 个运行错误。对同一截断答稿，两个种子相对追加 512 分别省生成 6,634／5,437 个 token。","development"),
        "mmlupro-cap512-mid-resume-routing-development":("477 题 · 320 中间续写的留折路由","答对 194／189，生成节省 50.785%／52.497%；两个开发种子均达门槛。","development"),
        "mmlupro-cap320-mid-continuation-development":("477／485 题 · 320 提前退出与中间续写","配对留折中 477 第二种子最多答对 184 题，离 189 题门槛差 5 题。","development"),
        "mmlupro-cap384-mid-continuation-development":("477／485 题 · 384 提前退出与中间续写","仅在 477 训练时第二种子最多答对 183 题，离 189 题门槛差 6 题。","development"),
        "mmlupro-cap512-mid-candidate-development":("477 题 · 320 续写候选的冻结及本机核验","954 个留折动作全部复现；两批共 16 题本机核验，动作、正误、生成和提交输入一致。","development"),
        "mmlupro-cap512-batch-budget-envelope-development":("477／485 题 · 固定 512 首答的生成预算下界","在 485 上仅 512 首答及原生推理就超出两个种子的半预算，整批提前停也未找到两批均可行的阈值。","development"),
        "mmlupro-cap384-paid-readout-routing-development":("477／485 题 · 384 读出后再决定是否续写","计入全部读出花费。加入分差和答稿支持后，477 第二种子最多答对 181。","development"),
        "mmlupro-cap384-arithmetic-exit-development":("477／485 题 · 从已生成算式直接退出","477 有效等式各出现 10 次，改对 2／3 题；联合留折选择少量，第二种子仍未达标。","development"),
        "mmlupro-early-stop-conditional-risk-development":("477／485 题 · 粗略答稿后的改对与改错预测","用折内后续动作训练早停风险，并比较 485 实测中间续写是否进入动作库。","development"),
        "mmlupro-cap512-early-exit-oracle-development":("477 题 · 同题同档时的早停成本下界","已知正误时，在两个种子分别答对 186／189 题所需的最低生成量相对 Original70 节省 58.70%／59.75%。","development"),
        "mmlupro-cap512-mid-transfer-485-development":("485 题 · 保持原批布局的 320 续写","补齐 406 个状态，匹配批次实测 367 次。追加 320 相比追加 512 分别少生成 20,069／18,365 个 token。","development"),
        "mmlupro-prompt-shared-exit-development":("477／485 题 · 题面共享选档","同一题的两个种子采用同一档，477 表现较高的留折规则答对 188／185 题。","development"),
        "mmlupro-prompt-topic-envelope-development":("477／485 题 · 按作者题型分档的事后上界","在录得的 477 正误和 485 乐观成本下，允许 320 档可达到 194／189。","development"),
        "mmlupro-mid-topic-transfer-development":("477／485 题 · 以实测续写收紧题型预算","用 485 实测的中间续写收紧 512 路由的生成成本下界；复核题型分档的可达性。","development"),
        "mmlupro-cap384-latent-capture-development":("477／485 题 · 原始 384 答稿表征","在已暴露的 800 个截断状态上，从冻结模型读取末位与最后 64 个答稿位置。","development"),
        "mmlupro-cap384-latent-routing-development":("477／485 题 · 答稿表征与早停","使用已付费的 384 答稿表征判断是否继续，逐状态完整计入补齐后的额外输入。","development"),
        "mmlupro-early-stop-frozen-q-development":("477／485 题 · 原版 Q 分数辅助选档","Q 分数用于后段选择时，477 两个种子在联合留折中答对 189／177 题。第二个种子未达标。","development"),
        "mmlupro-cap384-token-confidence-development":("477／485 题 · 截断答稿逐 token 概率实测","在已生成的 384 答稿上复算观测 token 的概率和分差，计入真实补齐输入。","development"),
        "mmlupro-cap384-confidence-routing-development":("477／485 题 · 逐 token 概率与早停","比较观察前后的留折选择，计入另付的全部输入成本。","development"),
        "mmlupro-early-stop-kernel-development":("477／485 题 · 非线性答稿早停","检验从同一份已付费答稿估计提前停止的准确率变化及生成成本。","development"),
        "mmlupro-near-cap-readout-development":("477／485 题 · 432 和 448 首答直接读出","1,364 次实测读出完整。448 在 485 两个种子均达开发门槛，477 第二种子答对 173 题。","development"),
        "mmlupro-near-cap-routing-development":("477／485 题 · 432 和 448 的两阶段选档","448 联合条件风险留折答对 485 的 128／127 题与 477 的 188／175 题。","development"),
        "mmlupro-near-cap-headroom-development":("477／485 题 · 实测续写在半预算下的正确数上界","已知每档正误与生成量时，477 第二种子从 432／448 继续最多答对 194／192 题。","development"),
        "mmlupro-near-cap-cascade-development":("477／485 题 · 432、448 与 512 三阶段早停","联合留折未过准确率门槛；477 第二种子在所有四个提前停止点的半预算事后上界为 199 题。","development"),
        "mmlupro-near-cap-observed-effort-development":("477／485 题 · 已付生成量的路由消融","加入已经生成的 token 和首个检查点批内统计，联合留折的 477 第二种子没有改善。","development"),
        "mmlupro-near-cap-runtime-development":("477／485 题 · 固定 448 端到端同批对跑","64 个实测状态逐题复现回放。485 两个种子的配对批分别由 23.96／22.62 秒降至 9.09／9.33 秒。","development"),
        "mmlupro-early-exit-token-allocation-development":("477／485 题 · 按预测生成量分配批内续写","448 联合模型在 485 答对 129／129 题，在 477 答对 187／176 题。","development"),
        "mmlupro-near-cap-compact-finish-development":("477／485 题 · 432 答稿上的 24-token 最后计算","117 个截断状态实测。477 的第二种子从 31 题升至 34 题，另三个种子没有改善。","development"),
        "mmlupro-near-cap-compact-finish-477-followup-development":("477 题 · 24-token 最后计算的剩余开发批","剩余 381 题双种子全测，第二种子从 140 题降至 138 题，抽样增益未复现。","development"),
        "mmlupro-first-pass-blind-development":("477 题 · 短盲解用作第一步","复核 954 个历史状态。224 档答对 159／158 题，生成节省 74.41%／75.34%。","development"),
        "mmlupro-first-pass-blind-physical-development":("477／485 题 · 短盲解的完整批次补验","重跑 192 个状态，477 改变批分组后逐题正误一致。","development"),
        "mmlupro-first-pass-blind-routing-development":("477 题 · 先盲解再按需运行 448","224 盲解后按需重做的留折答对 176／171 题，半预算事后上界 237／228 题。","development"),
        "mmlupro-first-pass-blind-checkpoint-development":("477 题 · 盲解 112 后先选档再读出","留折答对 163／161 题。可以读出、续盲解或改跑 448，半预算下的事后上界为 246／241。","development"),
        "mmlupro-first-pass-blind-pair-development":("477／485 题 · 两份互相独立的短解","192 个状态完成。优先采纳有效数值框时，双短解在两批的四个种子均无净增益。","development"),
        "mmlupro-prompt-native-switch-development":("477 题 · 生成前在短盲解与长解之间切换","加入换路优势门槛后答对 183／183 题；再显式估计双种子改错风险后为 182／182。","development"),
        "mmlupro-prompt-native-transfer-budget-development":("485 题 · 冻结长解的生成预算边界","两个种子共用路由。即使事后选取最省成本的题，至少要将 52 题从长解换为短解。","development"),
        "mmlupro-first-pass-blind-485-development":("485 题 · 全量短盲解开发账本","122 批、970 个状态。224 档答对 115／115 题，生成节省 75.68%／76.54%。","development"),
        "mmlupro-prompt-native-joint-development":("477／485 题 · 生成前共同选档留折","单题特征表现较高的一档使 485 答对 130／127、477 答对 191／186，四种子都达到生成预算。","development"),
        "mmlupro-prompt-batch-candidate-development":("477／485 题 · 冻结批预算候选","四个种子通过开发门槛。序列化后复现了 1,924 个留折入口动作。","development"),
        "mmlu-author-nontest-development":("MMLU · 作者非测试分区开发题库","1,151 道数值题已完成与历史验收题的重合筛查，共复核 4,604 个展示选项。","development"),
        "mmlu-author-dev-paired-probe":("MMLU · 非测试题的双种子同批开发采集","32 道作者非测试题的 64 个状态完成复判。两种子多答对 3／4 题，生成 token 节省 46.86%／36.60%。","development"),
        "mmlu-author-dev-native-replacements":("MMLU · 512 token 路径的低成本动作开发","27 道开发题的两个低成本动作均获实测。用 432 token 读出做整组回放，两个种子各多答对 2 题，生成 token 节省 56.82%／49.53%。","development"),
        "mmlu-author-dev-cap432-live":("MMLU · 96 道开发题的整策略同批比较","432 token 替换策略两种子生成节省 60.28%／58.38%，第一种子比 Original70 少答对 5 题。","development"),
        "mmlu-author-dev-native608-development":("MMLU · 截断路径的 608 token 实测","166 个开发状态实测完成。整策略回放的两种子均省逾 55% 生成 token，第一种子比 Original70 少答对 4 题。","development"),
        "mmlu-author-dev-verification-development":("MMLU · 截断题复核与独立重算","43 个截断状态实测了两种 96 token 动作。带初答复核没有改答，独立重算未改善准确率。","development"),
        "mmlu-author-dev-recourse-bound":("MMLU · 追加计算的事后预算检查","第一个种子需多答对 6 题。事后只选实测短动作最多修正 2 题，允许完整 Original70 回退可在预算内覆盖 6 题。","development"),
        "mmlu-author-dev-batch-policy-choices":("MMLU · 整批选择的事后上界与留折","事后可同时达到两种子门槛。只看题面做嵌套整批留折时，第一种子仍少答对 6 题。","development"),
        "mmlupro-incremental-readout-development":("MMLU · 答稿增加的选项证据","221 个截断状态实测答稿前后选项分数。扣除一半初始分数后净增 0／2 题，提交输入增加约 7.9 万 token。","development"),
        "mmlu-author-dev-postreadout-capture":("MMLU · 43 个截断状态的同批复验","复现 96 题开发组中的首选、分差和计费，保留读出模型分数和答稿。","development"),
        "mmlu-author-dev-postreadout-transfer":("MMLU · 完整回退门控的跨来源复验","在 477 题的截断状态训练后迁移到 96 道开发题。选项分数门控答对 47／58 题，生成节省 50.89%／52.45%。","development"),
        "mmlu-author-dev-capped-original-fallback":("MMLU · 160／256 token 的回退读出","用保存的 Original70 路径对截断终答执行数值读出。256 档加题面门控答对 46／55 题。","development"),
        "mmlu-author-dev-blind-fallback":("MMLU · 独立短求解的实际动作","隐藏初答和选项后实测 43 个开发状态。事后可纠正首种子的 6 道题，全部采纳最多净增 1 道。","development"),
        "mmlu-author-dev-blind-acceptance-transfer":("MMLU · 分歧采纳的跨来源复验","用历史开发题校准的 112 token 采纳规则迁移后未触发，两个种子答对 45／56 题。","development"),
        "mmlu-author-dev-blind-two-stage-transfer":("MMLU · 两档独立求解的续写决策","计入两次读出及续写提交的上下文，校准后保留 112 档，目标开发组答对 45／56 题。","development"),
        "mmlu-author-dev-direct-short-fallback":("MMLU · 直接短答后的 Original70 复算","对 18 道直接数值短答各补跑两种子。开发组分支合成后答对 54／59 题，生成节省 58.62%／56.60%；整组在线耗时待测。","development"),
        "mmlu-next-action-training":("MMLU · 后续动作收益训练 128 题","从筛查后的 794 道辅助训练题中固定 128 道，排除 ARC 的 24 个跨库题号。第一阶段用两个种子对照 Original70、按需短解投票和显示选项的单次短解。","preflight"),
        "arc-author-train-numeric-development":("ARC · 作者训练分区的数值开发题","按与封存题相同的数值评分口径整理 Challenge 23 题和 Easy 7 题。24 题在 MMLU 辅助题库有近重复，保留跨库题号供后续排重。","development"),
        "arc-short-vote-development":("ARC · 两条短解与按需第三次采样","60 个题目与种子状态中，前两条短解 45 次同答，答对 26 次；Original70 在这些状态答对 39 次。两种子在两个来源均未达准确率门槛。","development"),
        "arc-option-visibility-development":("ARC · 短解在开头看到选项的影响","相同种子、96 token 和停止规则下，提供选项后 Challenge 答对 13／14，Easy 答对 2／4。","development"),
        "arc-contiguous-development":("ARC · 一次连续的 192-token 原生推理","Challenge 答对 17／14，对照 18／18；Easy 答对 3／4，对照 6／7。全部 60 个推理前缀与对应原对照相符。","development"),
        "native-thinking-end-development":("ARC · 按结束标记分数提前作答","在旧 MMLU 开发组上仅按长度校准停止阈值。ARC 实跑四个来源与种子组合均节省超过 50% 生成 token，Challenge 答对 18／16，Easy 答对 3／5。","development"),
        "arc-short-final-development":("ARC · 同一停止状态后的 48-token 终答","复用真实停止状态，追加至多 48 token 的短终答，Challenge 答对 16／15，Easy 答对 4／5。完整策略墙钟待测。","development"),
        "short-draft-hidden-value-development":("短解后的模型表示与动作收益","188 个开发状态实测首答隐藏表示并计入追加输入。迁移到 ARC-Challenge 上，两个种子答对 15／11 题，对照 18／18。","development"),
        "first-short-transfer-development":("MMLU · 96-token 首答和按收益复算","两组各 32 道开发题。第二组实跑首答后按预测收益复算，两个种子答对 10／8 题，对照为 17／15。八个批次交替运行两臂并复判。","development"),
        "short-draft-continuation-development":("截断短答 · 沿原前缀继续计算","46 道开发题、两个种子。ARC-Challenge 加入续写动作后的留组回放为 18／12，对照 18／18；继续到第三段未增加该组正确数。","development"),
        "additional-short-repair-development":("MMLU · 32 道新增配对动作训练题","复用完整 Original70 对照，新增 64 份首答和 35 次复核。用 96 道训练代替 64 道后，ARC-Challenge 两个种子的正确数均未改变。","development"),
        "short-option-rotation-development":("ARC · 轮换选项与原生早停作答","96 道 MMLU 训练题上学习何时采纳题面证据。23 道 ARC-Challenge 开发实跑为 19／18，原版 18／18。两个种子均节省一半以上生成。","development"),
        "same-draft-repair-repeats-development":("ARC · 固定首答的重复复核","30 题双种子，51 个状态额外续写 153 次，15 个状态四次复核有对有错。训练标签由一次改为三次均值后，留题正确数没有提高。","development"),
        "first-short-repair-development":("MMLU 与 ARC · 沿用首答推理的短复核","两组 MMLU 各 32 题及 ARC 30 题均已补采。加入短复核，ARC-Challenge 在一半预算内两种子各可答对 19 题的事后组合首次出现在这三个动作中。跨组学习的策略实际回放为 17／11。","development"),
        "native-layer-readout-development":("MMLU 与 ARC · 比较短推理中四层的答案分数","444 个开发状态中，末层全部选项分数复现原记录。首组校准的第 14 层对比读出在第二组 96 题答对 41／48，对照为 52／54。","development"),
        "passage-value-action-development":("MMLU 与 ARC · 用题面原文提取数值依据","两组各 96 道 MMLU 中分别有 53／52 题的题面原文出现至少一个备选数字，其中 27／21 题的正确值在命中集合内。训练所得阈值未采纳原文提取动作。","development"),
        "balanced-option-letters-development":("MMLU 与 ARC · 数值选项轮换字母位置","222 道开发题实测每个选项处于每个字母位置时的分数，所有分支计入完整输入。由首组 MMLU 选定的策略在下一组答对 43／49 题，对照 52／54。","development"),
        "native-reverse-question-development":("MMLU 与 ARC · 给定候选答案的题干似然","222 道开发题的反向打分已实测。旧 96 题选中的融合权重为零。单用反向分数，两个 MMLU 组答对 29／96、23／96，ARC 答对 6／23 和 2／7。","development"),
        "arc-original-action-at-gate":("ARC · 提前停止状态中的原版 Q 动作","在相同状态执行冻结 Q 选择的原版动作，并逐条核对完整终答、生成和提交开销。","development"),
        "mmlu-author-unused-direct-fallback":("MMLU · 直接短答复算的下一组 96 题","冻结新的 96 道开发题、两个种子和两种策略。220 个迁移包归档项已核验，Panfeng 等待空闲窗口。","preflight"),
        "mmlu-author-dev-entry-native-transfer":("MMLU · 题面预测与短答入口分配","在过去 962 题上训练，用题面选 3／35 题改走原生推理。整组回放答对 48／53 题，全 35 题改走原生则为 54／53。","development"),
        "mmlu-author-dev-entry-blind224":("MMLU · 入口短答 112／224 配对实测","固定 35 道被分配直接短答的开发题，实际复判 140 条输出。延长到 224 后两个种子均从 16／35 降至 15／35。","development"),
        "mmlu-author-dev-conditional-option-rank":("MMLU · 按题训练的条件选项排序","477 题第二种子比 Original70 少 5 题；485 题两种子分别多对 32、40 题，生成开销各省一半以上。开发回放未通过跨来源门槛。","development"),
        "mmlu-author-dev-option-rank-transfer":("MMLU · 复用选项分数的重新排序","用旧 477 题的已付费读出训练，96 题开发组答对 47／55 题。","development"),
        "mmlu-author-dev-rank-then-fallback":("MMLU · 选项排序与完整回退","单来源校准的组合答对 49／57 题，生成节省 46.11%／48.95%。","development"),
        "mmlupro-legacy485-readout-vectors":("MMLU-Pro · 485 题历史读出复验","逐条复现 481 个已实测截断读出的首选、分差和输出计费。","development"),
        "mmlu-author-dev-rank-across-legacy":("MMLU · 跨来源校准的选项排序","477／485 题互留来源校准，96 题开发组答对 48／55 题，生成节省 60.28%／58.38%。","development"),
        "mmlu-author-dev-rank-recourse-cross-source":("MMLU · 跨来源排序与完整回退","完整回退的跨来源校准未选追加回退。48／55 题，首种子距门槛还差 3 题。","development"),
        "mmlu-author-dev-blind-option-fusion":("MMLU · 112／224 独立求解的全选项融合","在开发组答对 48／56 题。双阶段对照答对 49／55 题。","development"),
        "mmlupro-blind-option-vectors":("MMLU · 独立求解选项分数记录","重算 264 个开发状态的存档答稿，核对首选、分差与 token。","development"),
        "mmlupro-legacy485-blind-option-vectors":("MMLU-Pro · 485 历史短解选项分数","重算 481 个截断状态的 112／224 token 全选项分数。","development"),
        "mmlu-author-dev-blind-fusion-cross-source":("MMLU · 独立短解融合的按来源留出","112 档开发回放答对 51／57 题并节省 59.91%／58.16% 生成 token。477 留源仍退步。","development"),
        "mmlu-author-dev-blind-fusion-replication":("MMLU · 短解融合的 96 道新开发题复验登记","96 道作者辅助训练题已冻结。首批 8 题的双种子三策略已同批复判，整组进度 16／192。","preflight"),
        "mmlu-blind-fusion-holdout-protocol":("独立验收 · 105 道作者保留题的盲测协议","冻结两种子分批与本机复判。用上一轮 1,624 个历史输出验证报告。保留题尚未运行模型。","preflight"),
        "cuda-blind-fusion-transport":("CUDA · 冻结 112 token 融合复验","无 MLX 环境核验 213 项内容。三条 Torch 短解复现选项与计费。复验排队到新 Panfeng。","preflight"),
        "cuda-paired-development-transport":("CUDA · 96 题三策略迁移包","独立解压 CPU 运行复现两题、两个种子的 12 份输出和计费。等待 CUDA 预检交接。","preflight"),
        "torch-voC-paired-compatibility":("Torch · 固定权重三策略 CPU 执行检查","两道开发题、两个种子、12 份输出，核对三策略真实的生成、输入和耗时账本。","preflight"),
        "cuda-numeric-readout-preflight":("CUDA 迁移 · Torch 计费与停止预检","Torch CPU 固定权重复验 16 条选项，15 条首选一致。逐请求停止冒烟已通过，CUDA 已登记排队。","preflight"),
        "mmlupro-readout-margin-history-development":("MMLU-Pro · 低置信读出的历史开发复核","用原 477／485 开发题的已测动作回放低分差时继续生成，计入已支付的读出成本。","development"),
        "next-author-numeric-reserve":("后续独立验证 · 作者测试分区预检","封存 105 道未运行模型的作者测试题，按三个基准分开排批。正式运行仍需绑定候选。","preflight"),
        "tabmwp-author-train-development":("TabMWP · 作者训练分区开发题库","623 道数值题的独立集重合筛查已完成。逐一复核了 2,492 个数值选项。","development"),
        "tabmwp-schedule-tool-development":("TabMWP · 时刻表核验动作","在 623 道作者训练题中给出 582 条候选，均复判正确。CPU 诊断未接入冻结验收。","development"),
        "tabmwp-schedule-tool-holdout":("TabMWP · 冻结核验动作的留出评估","作者 dev 分区筛出 174 道留出题，167 个答案全部正确，7 题弃答。与冻结模型验收分别报告。","verified_local"),
        "tabmwp-schedule-route-preflight":("TabMWP · 时刻表动作和模型回退的运行预检","174 题双种子复现 334 次 CPU 正解，14 个弃答状态按原顺序提交给模拟回退。未运行模型。","preflight"),
        "tabmwp-schedule-hybrid-development-v1":("TabMWP · 时刻表核验与真实模型回退实测","48 道时刻表开发题上，CPU 核验加回退两种子均答对 47 题，生成 token 节省 99.01%／98.97%。","development"),
        "mmlupro-cap512-independent-847":("847 题 · Original70 同批配对验收","两种子准确率 +4.60／+6.14 个百分点，生成 token 节省 38.60%／42.54%，未达到 50%。","verification"),
    }
    known={child.name:child for child in RUNS.iterdir() if child.is_dir()}
    sourced={item["id"] for item in items}
    for name,path in sorted(known.items()):
        if name=="mmlupro-477-route-confirmation" or "voc-local-run-"+key(name) in sourced:
            continue
        assessment=path/("INDEPENDENT_RESULT.json" if name=="mmlupro-cap512-independent-847" else "AUDIT.json")
        if name in {"tabmwp-author-train-development", "mmlu-author-nontest-development"}:
            assessment=path/"EXPOSURE_AUDIT.json"
        if name=="mmlu-blind-fusion-holdout-protocol":
            assessment=path/"PROTOCOL.json"
        if name=="mmlu-author-unused-direct-fallback":
            assessment=path/"metal"/"RECONCILED.json"
            if not assessment.is_file():
                assessment=path/"REGISTRATION.json"
        if name=="mmlu-author-dev-blind-fusion-replication":
            assessment=path/"REGISTRATION.json"
        if name=="next-author-numeric-reserve":
            assessment=path/"PANEL_PREFLIGHT.json"
        if name=="cuda-numeric-readout-preflight":
            assessment=path/"TORCH_CPU_AUDIT.json"
        if name=="mmlupro-cap320-measured-routing-development" and not assessment.is_file():
            assessment=path/"477_ONLY.json"
        if name=="mmlupro-early-stop-conditional-risk-development" and not assessment.is_file():
            assessment=path/"WITHOUT_485_MID.json"
        if not assessment.is_file():
            continue
        artifact=copied(assessment,"audits",name+".json")
        title,summary,status=curated.get(name,(name.replace("-"," "),"已记录的开发或审计结果，具体计费和数据划分见本地审计。","development"))
        checkpoint=load(path/"manifest.json",{}) or {}
        stamp=timestamp(checkpoint.get("updated") or checkpoint.get("finished"))
        if name=="mmlu-author-dev-blind-fusion-replication":
            summary,phase,stamp=metal_fusion_progress(path)
            title="MMLU · 新开发组 96 题双种子短解融合实测"
            status="development" if phase=="complete" else "preflight"
        if name=="mmlu-author-unused-direct-fallback":
            live=direct_fallback_progress(path)
            if live:
                summary,phase,stamp=live
                status="development" if phase=="complete" else "preflight"
        versions=[{"version":"审计",**artifact}]
        extra_reports={
            "short-draft-hidden-value-development":[("CAPTURE.json","重放表示的模型输入与回执")],
            "first-short-transfer-development":[("RECOURSE_FROZEN.json","冻结的转交判据"),("RECOURSE_TRANSFER.json","分支回放"),("RECOURSE_CEILING.json","半数预算的事后上限"),("OPTION_EVIDENCE.json","多份短解的选项证据"),("live/AUDIT.json","整策略同批实跑"),("live/RECONCILED.json","逐题及重组批次计费复审")],
            "short-draft-continuation-development":[("ORIGINAL_REPLACEMENT.json","原版逐请求账本与共同动作下限"),("COMMON_ENTRY_TRANSFER.json","仅凭题面选择整策略的迁移"),("LEGACY_CONTINUATION_TRANSFER.json","历史续写标签按题去重"),("GREEDY_SOURCE_TRANSFER.json","跨历史题集的收益迁移"),("CONDITIONAL_CONTINUATION_GAIN.json","纠错与损坏概率"),("NATIVE_TRANSITION_GAINS.json","当前动作条件收益对照"),("PAIRED_RANKING.json","同价格五头动作排序"),("RETRIEVED_ACTION_GAINS.json","相似题收益迁移"),("MATCHED_EXTENSION_SOURCES.json","等量续写训练题来源对照"),("FORECAST_ATTRIBUTION.json","分别检验收益预测、成本预测及预算结转"),("ACTION_VALUE.json","四动作回放、错误归因与预算下限"),("third-segment/AUDIT.json","第三段续写实测")],
            "additional-short-repair-development":[("VERIFIED.json","逐题重评与配对准确率区间"),("ELIGIBILITY_TRANSFER.json","限制复核头训练样本的留组消融")],
            "short-option-rotation-development":[
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/REGISTRATION.json', '原版截短与终答预算登记'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/AUDIT.json', '47 题的双种子截短路径及逐题回报'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/FROZEN.json', '6 个挽回案例与 6 个匹配对照'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/PURCHASE_FROZEN.json', '按数值选项分差购买自然终答的冻结规则'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/MARGIN_DIAGNOSTIC.json', '分差识别值得购买的终答的训练诊断'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/prospective-math/REGISTRATION.json', 'MathQA 24 道前瞻开发题登记'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/prospective-math/live/VERIFIED.json', 'MathQA 整策略同窗实测、墙钟和配对区间'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/prospective-math/live/RESTART_CEILING.json', 'MathQA 同预算完整回退的事后上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/science-live/RESTART_CEILING.json', '科学开发组同预算完整回退的事后上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/science-live/VERIFIED.json', '三组科学开发题同窗实测'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/AUDIT.json', '相同最大预算重新分配推理与终答的训练回放'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/PAIRED.json', '同预算分配的配对区间、挽回与误伤'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/mmlu-author-training/AUDIT.json', '96 道 MMLU 作者训练题的同预算迁移'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/ALLOCATION_TRANSFER.json', '143 题的早期数值信号与同预算分配上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/FROZEN.json', '143 题训练的两种预算分配 Q'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/HELD_SOURCE.json', '双来源各自整组留出的 Q 回报'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/live/VERIFIED.json', '143 题 Q 的四组开发题整策略输出与配对区间'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/live/COST.json', '两来源成本预测的开发 WAPE'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/alternatives/AUDIT.json', '80 题两种固定分配与共同选题上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/source-q/alternatives/EXTENDED_MENU.json', '加入完整原版与既有短续写的可达上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/TRAINING.json', '95 道去重训练题的四动作实测回报'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/FROZEN.json', '四动作 Q、成本价格和五个自举头'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/HELD_SOURCE.json', '95 题四动作 Q 的整来源留出核查'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/PURCHASE_AUDIT.json', '原版购买排序、同成本随机选择与可达上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/live/VERIFIED.json', '四动作 Q 的八个分种子准确率、总量与实测耗时'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/RESULT.json', '剔除评估题和近似模板后的算术程序复核'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/paired/AUDIT.json', '按程序接题或弃答分层的 24 题三策略配对实跑'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/passage/AUDIT.json', '科学参考段落与等长度无关段落的盲读对照'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/early-probe/RANKS.json', '199 题推理前付费读出与原版购买排序'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/PAID_RESTART_BOUND.json', '先付短终答再重跑的可达上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/OPTIONAL_CEILING.json', '程序必须采纳与允许覆盖的成本消融'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/agreement/AUDIT.json', '算术答案与两次字母读出的分歧'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/REGISTRATION.json', '32 道前瞻 MathQA 开发题的题号、种子与训练排除'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/FROZEN.json', '48 道配对训练题的五头预算分配与算术索引'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/HELD_SOURCE.json', '两组各 24 道训练题的整组留出'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/live/REGISTRATION.json', '四种策略的轮换次序、同配额与费用匹配规则'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/AUDIT.json', '896 道历史题的实测草稿与算术预测一致性回放'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/ALLOCATION.json', '896 道题按相似题组留出的算术提前终答与可达上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/OPTION_EXIT.json', '896 道题的五选项短读出、按题族留出与同预算上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/QACTION.json', '896 道题连续成本阈值、原 Q 已选动作与贪心对照'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/draft64/AUDIT.json', '64 道题的真草稿、无草稿与别题草稿实际读出'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/draft64/numeric/AUDIT.json', '64 道题的 96-token 数值终答、复核费用与可达上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/draft64/literal/AUDIT.json', '64 道题的三个草稿长度的原生数值选项似然与完整账单'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/draft64/literal/PAID.json', '64 道题支付读出后继续原推理的成本、上限与留组验证'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/AUDIT.json', '256 道开发题的原生短答、同状态续写与双种子账单'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/SOURCE_GATE.json', '256 道开发题五折选择是否继续的准确率和成本'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256/HEADS.json', '512 个原版 Q 决策及五个头的消融'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32/live/VERIFIED.json', '32 题四策略同窗实跑、分种子账单与同费用回放'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/replication384/AUDIT.json', '384 道前瞻训练题的算术程序覆盖率与正确率'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/paired/TRANSFER.json', '24 道分层题的总体估计与开发回放'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/HELD_FORM_RANKS.json', '四个来源整组留出的长动作回报'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/PAIRED_RANK_TRANSFER.json', '配对排序与绝对效用模型的迁移'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/RANK_MATCHED_COST.json', '相同购买次数与实际费用的随机对照'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/MEDIUM_RESCUE.json', '中等续写能否挽回长动作独有的正确状态'),
                ('mmlu-transfer/science-training/original-stream-review/trajectory/SOURCE.json', '原版独有正确轨迹的数值出现位置'),
                ('mmlu-transfer/science-training/original-stream-review/trajectory/TRANSFER.json', '按数值出现位置提前作答的开发回放'),
                ('mmlu-transfer/science-training/original-stream-review/menu-visibility/AUDIT.json', '首轮隐藏选项的真实配对实验'),
                ('mmlu-transfer/science-training/original-stream-review/menu-visibility/DIRECT_COMMITMENT.json', '短推导直接作答与付费读出'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/AUDIT.json', '16 道训练题同窗配对动作'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/RANK_DIAGNOSTIC.json', '预算下可行题的实际预测排名'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/PREFIX_TRANSFER.json', '转原版前的前缀对齐与选择'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/AUDIT.json', '分层补采的 23 道作者训练题'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/REFIT_TRANSFER.json', '47 题重训后的动作迁移'),
                ('mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/live/VERIFIED.json', '47 题 Q 真正分批后的 ARC 结果、墙钟和账单'),
                ('mmlu-transfer/science-training/range-training-mixed/pair-read/AUDIT.json', '32 道训练题双种子、交换选项顺序的 128 次实测复核'),
                ('mmlu-transfer/science-training/range-training-mixed/RESUME16_FINAL_SOURCE.json', '短续写终答的 170 题留折与跨来源评估'),
                ('mmlu-transfer/science-training/range-training-mixed/RESUME16_FINAL_CEILING.json', '实跑短续写读出的开发事后上限'),
                ('mmlu-transfer/science-training/original-stream-review/gain-replicates/REFIT.json', '按题留出的五头 Q 四次均值与单次训练比较'),
                ('mmlu-transfer/science-training/original-stream-review/gain-replicates/AUDIT.json', '32 个固定状态的 128 条配对续写和各动作对标准误'),
                ('mmlu-transfer/science-training/original-stream-review/live/VERIFIED.json', '64-token 中途分流与同窗口 Original70 的 224 份实测输出'),
                ('mmlu-transfer/science-training/original-stream-review/live/BILLS.json', '中途分流计入读出、预取和完整重跑的逐笔账单'),
                ('mmlu-transfer/science-training/original-stream-review/reuse-live/VERIFIED.json', '冻结批预算并沿原推理流执行的 112 个真实决策'),
                ('mmlu-transfer/science-training/original-stream-review/reuse-live/BILLS.json', '原版动作推理与全部重复输入的复审'),
                ('mmlu-transfer/science-training/original-stream-review/ATTRIBUTION.json', '选动作失误来自成本预测还是准确率收益及匹配成本随机对照'),
                ('mmlu-transfer/science-training/original-stream-review/GAIN_TRANSFER.json', '题面和首段草稿对动作收益估计的整组迁移'),
                ('mmlu-transfer/science-training/original-stream-review/TWO_STAGE_TRANSFER.json', '末次读出可保留早答时的二阶段策略回放'),
                ('mmlu-transfer/science-training/original-stream-review/source/FRONTIER.json', '104 道训练题的动作可达性与双种子一致性'),
                ('mmlu-transfer/science-training/original-stream-review/transfer/FRONTIER.json', '四个开发组的双种子半预算事后上限'),
                ('mmlu-transfer/science-training/original-stream-review/cached-box/AUDIT.json', '首段缓存分支与完整重提的逐 token 对照'),
                ('mmlu-transfer/science-training/original-stream-review/gain-replicates/AUDIT.json', '同一源状态四次配对续写的收益标准误与留一次检验'),
                ('mmlu-transfer/science-training/original-stream-review/SPLITS.json', '训练、暴露开发及封存题面的去重核验'),
                ('mmlu-transfer/science-training/range-training-mixed/live/VERIFIED.json', '170 题训练后跨三组的真分流、动作变化与完整计费'),
                ('mmlu-transfer/science-training/range-training-mixed/BILLS_VERIFIED.json', '逐题核验选项、两种子得分及全部推理分支账单'),
                ('mmlu-transfer/science-training/range-training-mixed/ABSOLUTE_COST_TRANSFER.json', '生成与含输入总成本的实测预测误差'),
                ('mmlu-transfer/science-training/range-training-mixed/EASY_MENU.json', 'ARC-Easy 五个已测完整策略的最低生成预算'),
                ('mmlu-transfer/science-training/range-training-mixed/verdict/SOURCE_CV.json', '第五个逐项判真动作的 680 次读出与留折结果'),
                ('mmlu-transfer/science-training/range-training-mixed/expression/SOURCE_CV.json', '短算式与条件回退的训练结果'),
                ('mmlu-transfer/science-training/range-training-mixed/ORIGINAL_FLOOR.json', '仅缩短 Original70 最终回答可节省的生成上限'),
                ('mmlu-transfer/science-training/range-training-mixed/original-prefix/AUDIT.json', '原版真实轨迹的 64／128 个推理 token 训练先导'),
                ('mmlu-transfer/science-training/range-training-mixed/ABLATIONS.json', '新增 ScienceQA 与 TabMWP 的固定配置消融'),
                ('mmlu-transfer/science-training/range-training-mixed/actions/MATRIX.json', '32 道新训练题的 256 份实测分支回报'),
                ('mmlu-transfer/science-training/range-training-mixed/REGISTRATION.json', '32 题数据来源、去重与数值范围'),
                ('mmlu-transfer/science-training/range-training-mixed/PAID_ENTRY_REPLAY.json', '收费选项读出对动作预测的开发回放'),
                ('mmlu-transfer/science-training/range-training-mixed/FALLBACK_BOUND.json', '改用 Original70 的双种子共同预算上限'),
                ('mmlu-transfer/science-training/sciq/word-numbers/entry-q-live/VERIFIED.json', '四动作 Q 跨三组 112 份真实分流输出与计费'),
                ('mmlu-transfer/science-training/sciq/word-numbers/action-matrix/ENTRY_Q.json', '五头 Q 的分题留折和训练题型迁移'),
                ('mmlu-transfer/science-training/sciq/word-numbers/action-matrix/SUPPORT.json', '题面范围外的短答选择与回退诊断'),
                ('mmlu-transfer/science-training/sciq/word-numbers/action-matrix/MATRIX.json', '138 题双种子四个动作的配对训练矩阵'),
                ('mmlu-transfer/science-training/sciq/word-numbers/arc-resume-menu/AUDIT.json', 'ARC 四个完整动作的实测与配对预算下的可达上限'),
                ('mmlu-transfer/science-training/sciq/word-numbers/resume16-live/MENU.json', '相同题目和双种子上的动作覆盖上限'),
                ('mmlu-transfer/science-training/sciq/word-numbers/resume16-live/AUDIT.json', '16-token 续写在三个开发题集上的实测'),
                ('mmlu-transfer/science-training/sciq/word-numbers/resume16/AUDIT.json', '138 题短续写前缀的数值终答读出'),
                ('mmlu-transfer/science-training/sciq/word-numbers/deferred-final/VERIFIED.json', 'SciQ 三个实跑策略的重新评分与逐项计费'),
                ('mmlu-transfer/science-training/sciq/word-numbers/deferred-final/AUDIT.json', '固定 64 续写整策略双种子实跑'),
                ('mmlu-transfer/science-training/sciq/word-numbers/resume64/VALUE.json', '强制截停后是否值得续写的五头预测'),
                ('mmlu-transfer/science-training/sciq/word-numbers/resume64/AUDIT.json', '训练集中 258 个真实续写的分支回执'),
                ('mmlu-transfer/science-training/sciq/word-numbers/development/VERIFIED.json', '26 道科学开发题双种子整策略实跑、配对区间与三项成本'),
                ('mmlu-transfer/science-training/sciq/word-numbers/FROZEN.json', '138 道训练题的嵌套选择及冻结策略'),
                ('mmlu-transfer/science-training/sciq/word-numbers/training/AUDIT.json', '78 道新增训练题的分歧复核回执'),
                ('mmlu-transfer/science-training/sciq/word-numbers/REGISTRATION.json', '英文整数选项的 104 道新题及冻结分组'),
                ('mmlu-transfer/science-training/sciq/disputed-trace/ROTATIONS.json', '一至四次轮换的实付账单与字母位置偏差'),
                ('mmlu-transfer/science-training/sciq/disputed-trace/AUDIT.json', '带早停推理草稿的分歧复核实跑与折外纠错'),
                ('mmlu-transfer/SCIENCE_TRACE_READOUT.json', '科学训练折中用已生成文本校准终答'),
                ('mmlu-transfer/SCIENCE_SHORT_TRANSFER.json', 'SciQ 训练的短答购买与采纳规则迁移'),
                ('mmlu-transfer/science-training/sciq/paired/AUDIT.json', '科学训练 60 题双种子配对实跑与逐题账单'),
                ('mmlu-transfer/science-training/sciq/pilot/AUDIT.json', '首 8 题 Original70、早停与短答实跑'),
                ('mmlu-transfer/science-training/sciq/REGISTRATION.json', 'SciQ 来源、去重与训练题登记'),
                ('mmlu-transfer/science-training/SCREEN.json', '既有训练集科学题型筛查'),
                ('mmlu-transfer/compact-live/VERIFIED.json', '紧凑执行的三项成本、准确率和预测误差'),
                ('mmlu-transfer/arc-all-short/AUDIT.json', '30 道 ARC 双种子全短答整策略实跑'),
                ('mmlu-transfer/SHORT_AFTER_NATIVE.json', '原生早停后追加短答的纠错回放'),
                ('mmlu-transfer/compact-live/AUDIT.json', '紧凑分批后的 MMLU 与 ARC 整策略实跑'),
                ('mmlu-transfer/SHORT_TEXT_VERIFIED.json', '短答和题面证据融合的分种子成本复核'),
                ('mmlu-transfer/CALIBRATED_SHORT_RETRY.json', '短答融合后是否值得追加计算'),
                ('mmlu-transfer/short-text-live/AUDIT.json', '三路读出 32 次真实执行与耗时'),
                ('mmlu-transfer/SHORT_TEXT_CALIBRATION.json', '按短答是否直接给数值校准三路权重'),
                ('mmlu-transfer/FUSION_PURCHASE.json', '逐项停用原生读出与题面读出'),
                ('mmlu-transfer/FUSION_VERIFIED.json', '四路读出的逐题复评、成本预测与区间'),
                ('mmlu-transfer/fusion-live/AUDIT.json', '四路读出 32 次真实运行'),
                ('mmlu-transfer/FUSED_RETRY.json', '四路读出后的原版重算'),
                ('mmlu-transfer/PAID_SHORT_FUSION.json', '付费取回各路证据后选答案'),
                ('mmlu-transfer/QUANTITY_ACTION.json', '794 道训练题上的文字数量证据'),
                ('mmlu-transfer/LEGACY_SHORT_TRANSFER.json', '485 题历史短答的重算价值迁移'),
                ('mmlu-transfer/AFTER_SHORT_ENTRY.json', '112-token 短答后的四动作与预算上限'),
                ('mmlu-transfer/short-costs/AUDIT.json', '138 个短答状态逐题实际账单'),
                ('mmlu-transfer/retrieved/ADOPTION.json', '段落摘录证据是否值得采纳'),
                ('mmlu-transfer/retrieved/AUDIT.json', '215 道原句摘录的真实模型读出'),
                ('mmlu-transfer/ENTRY_PATH_PORTFOLIO.json', '按核实的批内账单学习入口分流'),
                ('mmlu-transfer/AUDIT.json', '冻结早停策略在两个 MMLU 开发组的复查'),
                ('mmlu-transfer/TERMINAL_ACTIONS.json', '完整检查点后选择的成本与上限'),
                ('mmlu-transfer/ENTRY_PORTFOLIO.json', '题面入口分流的实得结果与事后上限'),
                ('mmlu-transfer/ALTERNATIVE_OVERLAP.json', '低成本回退与早停的逐题纠错'),
                ('live-complete/RESCUE_ADOPTION.json', '分别学习购买和采纳'),
                ('live-complete/RESCUE_RANKING.json', '动作收益排序与可纠错题'),
                ('live-complete/RESCUE_OPTION_EVIDENCE.json', '追加作答的选项证据'),
                ('live-complete/CAPPED_Q_FINAL.json', '截短原 Q 终答的可纠错范围'),
                ('live-complete/CAPPED_Q_PURCHASE.json', '学习购买原 Q 终答'),
                ('stop-deferral/AUDIT.json', '推迟早停的配对回放'),
                ('layer-posterior/AUDIT.json', '中间层读出与最终选择'),
                ("live-complete/RESCUE_TRANSFER.json","原生作答后追加独立短答或复核"),
                ("live-complete/VERIFIED.json","23 道双种子整策略复审、耗时及配对区间"),
                ("live-complete/AUDIT.json","六批真实执行记录"),
                ("live-smoke/AUDIT.json","八道开发题双种子整策略运行"),
                ("NATIVE_ENTRY_DISPUTES.json","学习何时采用题面答案"),
                ("MATCHED_NATIVE_TRANSFER.json","同类原生早停状态训练"),
                ("DISPUTED_SHORT_FINAL.json","分歧时的短终答与可纠错范围"),
                ("NATIVE_COMBINATION.json","原生早停与题面证据"),
                ("DEBIASED_GATE.json","低成本位置校正分流"),
                ("LABEL_POSITION_AUDIT.json","不使用答案估计字母位置偏差"),
                ("ENTRY_GATE.json","两阶段题面分流与训练账单")],
            "same-draft-repair-repeats-development":[("PAIR_EVIDENCE.json","两份已付费答案的交叉选项证据"),("REPLICATED_MENU_BOUND.json","四次复核均值与分种子预算上限"),("SIGNAL_AND_TRANSFER.json","重复收益的按题留折评估"),("CONSENSUS_REPLAY.json","分歧后多次付费复核")],
            "first-short-repair-development":[("ENTRY_SHORT_ROUTING.json","题面入口与首答后分流"),("LEGACY_RISK_TRANSFER.json","485 题历史收益预测迁移"),("MENU_CEILING.json","新增短复核的可达性"),("PAIRED_VALUE_TRANSFER.json","五头动作收益的跨组回放"),("NESTED_PAIRED_Q.json","按题嵌套复核与成本预测误差"),("BATCH_BUDGET_TRANSFER.json","实测批次内的预算分配"),("ADOPTION_TRANSFER.json","付费复核及复核后采纳的两步选择")],
            "arc-short-vote-development":[("SEQUENTIAL_POLICY.json","购买第二份短解的按题留折策略")],
        }
        if name == "short-option-rotation-development":
            cohort = (path / "mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified"
                      / "capped-tail/budget-split/common-menu/program-check/prospective-budget32/archive896/paired-training256")
            for filename, label in (
                ("calculation/AUDIT.json", "64 道开发题的短算式实测与原生草稿消融"),
                ("calculation/without-example/AUDIT.json", "相同问题和种子移除算式示例后的实测"),
                ("calculation/ROUNDING.json", "选项精度与严格算式匹配的覆盖率"),
                ("native-tail/AUDIT.json", "同一推理状态追加 96、224、384 token 的准确率与完整费用"),
                ("native-tail/COMMITMENT.json", "按题面数字核对原生算式的早停审计"),
                ("native-tail/STOPPING.json", "按题五折的逐阶段早停与同预算事后上限"),
                ("native-tail/hidden96/CAPTURE.json", "原生短答隐状态采集与逐项分数复核"),
                ("native-tail/hidden96/FIT.json", "五个数值选项校准和按题留折的实际成本"),
                ("native-tail/text-evidence/SOURCE.json", "原生算式和结论词的按选项留折评分"),
                ("mixed-budget/extra-source/expression-adapter/TRAINED.json", "短算式 LoRA 训练集、权重及训练秒数"),
                ("mixed-budget/extra-source/expression-adapter/AUDIT.json", "短算式接受与回退策略的两组实测组件"),
                ("mixed-budget/extra-source/expression-adapter/replicates/AUDIT.json", "三次配对算式采样及同批次底模对照"),
                ("mixed-budget/extra-source/expression-adapter/reinvestment/TRANSFER.json", "将生成预算留给困难题的冻结策略"),
                ("mixed-budget/extra-source/expression-adapter/executable/AUDIT.json", "训练算式检索与模型评分的比较"),
                ("mixed-budget/extra-source/expression-adapter/extended/AUDIT.json", "三种原生长度与三种短算式策略的冻结选择"),
                ("mixed-budget/extra-source/expression-adapter/extended/SOURCE.json", "270 道来源开发题的全部九组条件"),
                ("mixed-budget/extra-source/expression-adapter/extended/TRANSFER.json", "351 道迁移开发题的九组原始结果"),
                ("mixed-budget/extra-source/expression-adapter/extended/sequential/AUDIT.json", "提前读取与继续推理的 60 组逐种子结果"),
                ("mixed-budget/extra-source/expression-adapter/extended/ROUTES.json", "按既有程序、检索与原生分支核对纠正和误改"),
                ("mixed-budget/extra-source/expression-adapter/live16/AUDIT.json", "16 道开发题按种子配对的整策略计时"),
                ("mixed-budget/extra-source/expression-adapter/live16/RECONCILED.json", "16 道开发题逐题复评分与组件回放差异"),
                ("mixed-budget/extra-source/expression-adapter/prior/AUDIT.json", "数值选项的无题面分数与 28 组长度校准"),
                ("mixed-budget/extra-source/expression-adapter/prior/action/AUDIT.json", "按原 Q 动作分配长度，两个曝光开发组的 16 组结果"),
                ("mixed-budget/extra-source/expression-adapter/EMISSION_AUDIT.json", "更正历史程序答案重复加框的输出折算"),
                ("mixed-budget/extra-source/expression-adapter/reserved-transfer/FROZEN.json", "175 道迁移诊断题的新读出前冻结的策略及题单"),
                ("mixed-budget/extra-source/expression-adapter/reserved-transfer/AUDIT.json", "128 道预留模型分支与 47 道程序题的首次冻结读出"),
                ("mixed-budget/extra-source/expression-adapter/reserved-transfer/live16/AUDIT.json", "迁移诊断 16 题，同窗双种子整策略耗时与费用"),
                ("mixed-budget/extra-source/expression-adapter/reserved-transfer/live16/RECONCILED.json", "新策略实跑账单的逐题重评分和回放差异"),
                ("mixed-budget/extra-source/expression-adapter/stop-release/AUDIT.json","终答 96、192、320 token 的提前收束条件"),
                ("mixed-budget/extra-source/expression-adapter/stop-release/TRANSFER.json","351 道开发题的冻结缩短规则、误改与费用"),
                ("mixed-budget/extra-source/expression-adapter/stop-release/value/AUDIT.json","在 192、512 与完整自然终答间选择的五头模型"),
                ("mixed-budget/extra-source/expression-adapter/stop-release/value/conservative/AUDIT.json","保留默认终答与少量提前结束的比较"),
                ("mixed-budget/extra-source/expression-adapter/stop-release/value/conservative/transfer175/AUDIT.json","175 道题的保守收束复审"),
                ("mixed-budget/extra-source/expression-adapter/concise-stop/AUDIT.json","48 道 STOP 开发题的原始提示与简短计算提示对照"),
                ("mixed-budget/extra-source/expression-adapter/concise-stop/frontier/AUDIT.json","简短计算提示在三个生成位置的实际终答"),
                ("mixed-budget/extra-source/expression-adapter/author-exit/POLICY_AUDIT.json","用 1,600 道作者训练题校准额外算式出口的完整账单"),
                ("mixed-budget/extra-source/expression-adapter/science-transfer/AUDIT.json","56 道科学开发题的整策略双种子实跑"),
                ("mixed-budget/extra-source/expression-adapter/science-transfer/RECONCILED.json","科学题整策略重评分、完整账单与终答预算"),
                ("mixed-budget/extra-source/expression-adapter/science-prefix/AUDIT.json","科学题原生推理前 0 至 256 个 token 的实测数值读出"),
                ("mixed-budget/extra-source/expression-adapter/science-prefix/purchase/AUDIT.json","SciQ 选出的低置信回退规则在两组 ARC 的配对迁移"),
                ("mixed-budget/extra-source/expression-adapter/science-prefix/author64/AUDIT.json","作者训练 47 题在 64 个推理 token 的实测与购买上限"),
                ("mixed-budget/extra-source/expression-adapter/science-prefix/author64/purchase/AUDIT.json","五种训练题型轮流留出后，购买 Original70 的回放"),
                ("mixed-budget/extra-source/expression-adapter/science-prefix/author64/arithmetic/AUDIT.json","47 道作者训练题的早期算式与数值特征、同成本随机对照"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/TRAINED.json","按题族隔开训练的换序字母 LoRA 权重与训练耗时"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/evaluation/AUDIT.json","换序读出在作者留出题和三个已曝光 MathQA 组的账单"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/verifier/TRAINED.json","逐候选数值打分的 LoRA 训练与权重哈希"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/verifier/evaluation/AUDIT.json","逐候选读出、换序一致性、完整提交成本及迁移"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/verifier/evaluation/MATCHED_RANDOM.json","固定核验成本下，等次数随机接受与实际选择比较"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/verifier/live-math16/RECONCILED.json","16 道 MathQA 两策略实跑、逐题计费与回放误差"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/verifier/live-math16/SAMPLING.json","16 题试跑构成与 175 题历史组的差别"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/verifier/live-science/RECONCILED.json","56 道科学开发题的两策略实跑、分种子费用及耗时"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/verifier/transport/CPU.json","四个无标签固定输入的 Torch CPU 与 MLX 跨运行时复核"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/verifier/transport/SHARED_PREFILL.json","四个实际输入复用 KV 缓存的读数、费用与时间"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/verifier/purchase/AUDIT.json","仅凭题面先判断是否需支付核验费用的开发试验"),
                ("mixed-budget/extra-source/expression-adapter/option-adapter/verifier/live-science/CEILING.json","科学题已实测动作在半数预算下的可达正确数"),
                ("mixed-budget/extra-source/expression-adapter/native-reserve/FROZEN.json","按 175 题抽样成本波动冻结的原生续写规则"),
                ("mixed-budget/extra-source/expression-adapter/native-reserve/SOURCE.json","270 道开发题的按题族留折、成对结果"),
                ("mixed-budget/extra-source/expression-adapter/native-reserve/TRANSFER.json","冻结的 224-token 分流在 351 道历史开发题的结果"),
                ("mixed-budget/extra-source/expression-adapter/native-reserve/TRANSFER175.json","冻结的 224-token 分流对 175 道已曝光题的复审"),
                ("mixed-budget/extra-source/expression-adapter/native-reserve/REVIEW.json","本轮权重、代码、批次与实际账单清单"),
                ("mixed-budget/extra-source/expression-adapter/stop-release/REVIEW.json","本版策略、代码、模型与实跑回执索引"),
                ("mixed-budget/extra-source/expression-adapter/batch-forecast/REVIEW.json","批次生成预测的源码、模型系数文件和验证摘要"),
                ("mixed-budget/extra-source/expression-adapter/batch-forecast/state/AUDIT.json","题面与已付费推理状态预测原版每批生成量的误差"),
                ("mixed-budget/extra-source/expression-adapter/RELEASE.json", "短算式与检索版本、源码和结果校验"),
                ("mixed-budget/extra-source/SOURCE.json", "另外 270 道不同题族的两个预算和完整原版"),
                ("mixed-budget/extra-source/FROZEN.json", "在另外 270 题上训练、冻结的早停规则与价格"),
                ("mixed-budget/extra-source/trusted-review/SOURCE.json", "两种有来源的廉价复核对 73／95 道程序题的纠正与误改"),
                ("mixed-budget/extra-source/natural-finish/AUDIT.json", "终答额外 16、32、64 token 的两组开发对照"),
                ("mixed-budget/extra-source/DECISIONS.json", "702 次冻结决策、分阶段赢输与实际成本差"),
                ("mixed-budget/extra-source/TRANSFER.json", "冻结早停规则在原 351 道开发题的准确率与完整费用"),
                ("mixed-budget/SOURCE.json", "按历史比例合并 95 道程序直答与 256 道未接题"),
                ("mixed-budget/margin/SOURCE.json", "追加 416 或 448 token 的逐种子实测读出与费用"),
                ("mixed-budget/margin/ACTION.json", "按原 Q 动作选择追加预算的五折结果"),
                ("mixed-budget/margin/CHECKPOINT.json", "原生 384-token 状态上再决定是否继续"),
                ("mixed-budget/margin/PAIRED.json", "同题增减、配对区间与两种子共用选择的事后界限"),
                ("candidate-arithmetic/SOURCE.json", "3,063 道作者训练题的数值选项排序、算术消融与回退成本"),
                ("formula-classes/SOURCE.json", "从作者训练题学习算式，并按运算结果选择数值选项"),
            ):
                if (cohort / filename).is_file():
                    versions.append({"version": label, **copied(cohort / filename, "audits",
                                     "paired-training256-" + filename.replace("/", "-").lower())})
        for filename,label in extra_reports.get(name,[]):
            report=path/filename
            if report.is_file():
                versions.append({"version":label,**copied(report,"audits",name+"-"+filename.replace("/","-").lower())})
        if name=="mmlu-next-action-training":
            for filename,label in (("CAPPED_TRAINING_JOIN_SMOKE.json","续写训练数据读取与计费核验"),("CAPPED_ACTION_TRANSPORT.json","截断题计数与续写包核验"),("TRANSPORT.json","运行包及排期"),("torch-old-smoke/AUDIT.json","旧题三动作 Torch CPU 核验"),("PHASE2_TRANSPORT.json","短复核附加包及来源核验"),("torch-repair-old-smoke/AUDIT.json","旧题短复核 CPU 计费实测")):
                report=path/filename
                if report.is_file():
                    versions.append({"version":label,**copied(report,"audits",name+"-"+report.parent.name+"-"+report.stem.lower()+".json")})
        if name in {"native-thinking-end-development","arc-short-vote-development","arc-option-visibility-development",
                    "arc-contiguous-development","arc-short-final-development","arc-original-action-at-gate"}:
            for filename,label in (("REGISTRATION.json","运行登记"),("CALIBRATION.json","192 个历史状态的停止阈值校准"),
                                   ("VALUE_TRANSFER.json","按原 Q 动作的实测收益选终答"),("BOUNDED_STOP.json","原版 STOP 终答的限长对照"),("ORACLE_BOUND.json","两动作在半数生成预算下的可达正确数"),("MULTI_ACTION_BOUND.json","七个实测动作的可达正确数"),("QUESTION_ACTION_TRANSFER.json","按题留一的七动作选择"),("PREFIX_TEXT_VALUE.json","按题面和已生成推理预测终答收益"),("TRAINING_MENU_BOUND.json","三动作训练组合的事后可达上限"),("PHASE1_PAIRED_ACTION_Q.json","五头配对动作选择的按题留折结果")):
                report=path/filename
                if report.is_file():
                    versions.append({"version":label,**copied(report,"audits",name+"-"+report.stem.lower()+".json")})
        if name=="mmlu-blind-fusion-holdout-protocol":
            for filename,label in (("HISTORICAL_GRADER_CHECK.json","1,624 个历史输出复判"),
                                   ("DEVELOPMENT_BLINDING_CHECK.json","开发题遮蔽标签验证")):
                check=path/filename
                if check.is_file():
                    versions.append({"version":label,**copied(check,"audits",name+"-"+check.stem.lower()+".json")})
        if name=="mmlu-author-dev-blind-fusion-cross-source":
            detail=path/"BATCH_SENSITIVITY.json"
            if detail.is_file():
                versions.append({"version":"固定排序器的短解消融与逐批稳定性",**copied(detail,"audits",name+"-batch-sensitivity.json")})
        if name=="mmlu-author-unused-direct-fallback":
            for filename,label in (("REGISTRATION.json","试验登记"),("TRANSPORT.json","运行前的单卡封包"),("QUEUE_DISPOSITION.json","GPU 复验撤回回执"),("old-metal-smoke/AUDIT.json","旧题批的整策略测试"),
                                   ("EXPOSURE_CHECK.json","题面重合筛查"),("ENTRY_COVERAGE.json","各来源的触发范围"),("metal/BLIND_GRADING.json","遮蔽标签后复判"),("metal/ACCEPTANCE_DIAGNOSIS.json","复算分支的改对与改错"),("metal/BATCH_ROUTE_DIAGNOSIS.json","按批切换的跨组检验"),("metal/PAID_ANSWER_SELECTOR.json","二次答案选择器"),("metal/PROMPT_OPTION_MARGIN.json","全路径数值选项读出"),("metal/OPTION_BIAS_CALIBRATION.json","校正选项偏好"),("metal/FIRST_STATE_READOUT.json","Q 选动作前的原生推理读出"),("metal/FIRST_STATE_LITERAL_EVIDENCE.json","计算文字中的数值证据"),("metal/PROGRESSIVE_READOUT.json","128 与 256 token 的逐段回放"),("metal/PREFIX_CONTINUATION_VALUE.json","按题留折训练的继续计算价值"),("metal/CHECKPOINT_AGREEMENT.json","两次推理读出一致时的成本和成败")):
                report=path/filename
                if report.is_file():
                    versions.append({"version":label,**copied(report,"audits",name+"-"+report.stem.lower()+".json")})
        if name=="cuda-numeric-readout-preflight":
            report=path/"panfeng-62009981"/"STATUS.json"
            if report.is_file():
                versions.append({"version":"实例实查与停机回执",**copied(report,"audits",name+"-62009981-window.json")})
        if name=="mmlu-author-dev-entry-native-transfer":
            for filename,label in (("REGISTRATION.json","作答前的冻结选择"),
                                   ("SOURCE_TRANSFER.json","题面收益排序的按来源留出"),
                                   ("SHORT_CONFIDENCE.json","短答直接作答与选项分差实测"),
                                   ("MARGIN_FALLBACK.json","短答读出后的付费回退校准")):
                report=path/filename
                if report.is_file():
                    versions.append({"version":label,**copied(report,"audits",name+"-"+report.stem.lower()+".json")})
        if name=="cuda-blind-fusion-transport":
            for filename,label in (("TORCH_CPU_BRANCH_CHECK.json","Torch 短解复现"),
                                   ("FUTURE_RESERVE_PREFLIGHT.json","105 题保留集无推理预检")):
                detail=path/filename
                if detail.is_file():
                    versions.append({"version":label,**copied(detail,"audits",name+"-"+detail.stem.lower()+".json")})
        if name=="mmlu-author-dev-blind-fusion-replication":
            for path_, label in ((path/"LIVE_SMOKE.json","旧批在线核对"),
                                  (path/"metal"/"PARTIAL.json","新开发组首批进度"),
                                  (path/"metal"/"FIRST_BATCH_RECONCILED.json","首批答案与费用复判"),
                                  (path/"metal"/"FIRST_BATCH_RANK_ONLY_ABLATION.json","首批关闭短解的配对回放"),
                                  (path/"metal"/"RECONCILED.json","最新答案与费用复判"),
                                  (path/"metal"/"RANK_ONLY_ABLATION.json","固定排序器关闭短解"),
                                  (path/"metal"/"ROUTE_DIAGNOSIS.json","按实际执行路径核对改对与改错")):
                if path_.is_file():
                    versions.append({"version":label,**copied(path_,"audits",name+"-"+path_.stem.lower()+".json")})
        if name=="mmlupro-cap512-independent-847":
            for filename,label in (("INDEPENDENT_VERIFIED.json","全量复审"),
                                   ("WALL_TIME_AUDIT.json","耗时复核"),
                                   ("RUNTIME_RECOVERY.json","续跑凭证")):
                detail=path/filename
                if detail.is_file():
                    versions.append({"version":label,**copied(detail,"audits",name+"-"+detail.stem.lower()+".json")})
        if name=="mmlupro-cap-checkpoint-routing-development":
            detail=path/"WITH_MEASURED_384.json"
            if detail.is_file():
                versions.append({"version":"开放实测 384 读出",**copied(detail,"audits",name+"-measured-readout.json")})
        if name=="mmlupro-mixed-short-route-development":
            detail=path/"WITH_BLIND.json"
            if detail.is_file():
                versions.append({"version":"开放短独立求解",**copied(detail,"audits",name+"-blind-recourse.json")})
        if name=="mmlupro-batch-pressure-route-development":
            detail=path/"RESTRICTED_LONG.json"
            if detail.is_file():
                versions.append({"version":"限制额外 512-token 续写",**copied(detail,"audits",name+"-restricted-long.json")})
        if name=="mmlupro-cap384-proposal-verification-development":
            detail=path/"ROUTING.json"
            if detail.is_file():
                versions.append({"version":"同折预算路由复测",**copied(detail,"audits",name+"-routing.json")})
        if name=="mmlupro-cap320-measured-routing-development":
            detail=path/"477_ONLY.json"
            if assessment!=detail and detail.is_file():
                versions.append({"version":"仅 477 题训练和留折",**copied(detail,"audits",name+"-477-only.json")})
        if name=="mmlupro-cap320-paced-risk-development":
            for filename,label in (("477_ONLY.json","仅 477 题训练和留折"),("AUDIT_PRESSURE_PRICE.json","按批内截断比例调整价格")):
                detail=path/filename
                if detail.is_file():
                    versions.append({"version":label,**copied(detail,"audits",name+"-"+detail.stem.lower()+".json")})
        if name=="mmlupro-cap320-deferred-routing-development":
            detail=path/"CONDITIONAL_LATE.json"
            if detail.is_file():
                versions.append({"version":"延后决策的条件风险模型",**copied(detail,"audits",name+"-conditional-late.json")})
        if name in ("mmlupro-cap512-mid-resume-development","mmlupro-cap512-mid-candidate-development"):
            filename,label = (("CAP_COMPARISON.json","同状态三档对照") if name=="mmlupro-cap512-mid-resume-development"
                              else ("RUNTIME_CHECK.json","本机运行与计费核验"))
            detail=path/filename
            if detail.is_file():
                versions.append({"version":label,**copied(detail,"audits",name+"-"+detail.stem.lower()+".json")})
        if name=="mmlupro-early-stop-conditional-risk-development":
            detail=path/"WITHOUT_485_MID.json"
            if assessment!=detail and detail.is_file():
                versions.append({"version":"485 中间续写补齐前",**copied(detail,"audits",name+"-before-transfer.json")})
        if name=="mmlupro-early-exit-token-allocation-development":
            detail=path/"EARLIER_CAPS.json"
            if detail.is_file():
                versions.append({"version":"320／384 首答对照",**copied(detail,"audits",name+"-earlier-caps.json")})
        if name=="mmlupro-prompt-native-switch-development":
            for filename,label in (("PRICE_ONLY.json","仅 token 价格"),("MARGIN_ONLY.json","加换路门槛")):
                detail=path/filename
                if detail.is_file():
                    versions.append({"version":label,**copied(detail,"audits",name+"-"+detail.stem.lower()+".json")})
        if name=="mmlupro-prompt-native-joint-development":
            for filename,label in (("INTEGER_TARGETS.json","整数预算校准"),("FRACTIONAL_TARGETS.json","单题特征留折"),
                                   ("BATCH_BUDGET.json","按批分配预测预算")):
                detail=path/filename
                if detail.is_file():
                    versions.append({"version":label,**copied(detail,"audits",name+"-"+detail.stem.lower()+".json")})
        if name=="mmlupro-prompt-batch-candidate-development":
            detail=path/"RUNTIME_CHECK.json"
            if detail.is_file():
                versions.append({"version":"同批端到端实测",**copied(detail,"audits",name+"-runtime.json")})
        if name=="tabmwp-schedule-tool-holdout":
            detail=path/"REGISTRATION.json"
            if detail.is_file():
                versions.append({"version":"留出登记",**copied(detail,"audits",name+"-registration.json")})
        if name=="next-author-numeric-reserve":
            detail=path/"EXPOSURE_AUDIT.json"
            if detail.is_file():
                versions.append({"version":"来源与重合筛查",**copied(detail,"audits",name+"-exposure.json")})
        if name=="mmlu-author-dev-cap432-live":
            detail=path/"COST_AND_ACCURACY.json"
            if detail.is_file() and load(detail)["development_sha256"]==artifact["sha256"]:
                versions.append({"version":"成本与配对区间",**copied(detail,"audits",name+"-comparison.json")})
        if name=="cuda-numeric-readout-preflight":
            for filename,label in (("TORCH_CPU_DECODE_SMOKE.json","逐请求停止预检"),("QUEUE.json","Panfeng 排队登记")):
                detail=path/filename
                if detail.is_file():
                    versions.append({"version":label,**copied(detail,"audits",name+"-"+detail.stem.lower()+".json")})
        inclusive=path/"INPUT_INCLUSIVE_REPLAY.json"
        if name=="mmlupro-original-q-checkpoints-development" and inclusive.is_file():
            versions.append({"version":"含输入成本回放",**copied(inclusive,"audits",name+"-input-inclusive.json")})
        items.append(entry("voc-local-run-"+key(name),title,"experiment",
                           summary=summary,updatedAt=stamp or artifact["updatedAt"],status=status,
                           dateBasis="运行结束记录或审计文件修改时间",
                           localPath=artifact["localPath"],versions=versions))
    for identity,title,asset,detail in (
        ("voc-local-485-audit","MMLU-Pro · 485 题本机双种子复跑",RUNS/"AUDIT_BY_SEED.json",
         "970 个题目与种子配对，2,910 个输出。修复策略两种子 −1.24 和 +3.71 点；生成 −20.87%，总 token +2.75%，耗时 −35.09%。"),
        ("voc-original70-paired-se","Original70 · 四续写配对标准误重训",PROJECT_ROOT/"original70-paired-se"/"choices.csv",
         "训练 70 题、单独验证 30 题。原 Q 与配对重训 Q 在 30 道验证题上的动作一致。"),
        ("voc-local-reproduction-notes","本机复跑记录与做法",RUNS/"LOCAL_REPRODUCTION.md",
         "汇总 Original70、485 题复跑、257 题 MathBench 和 477 题 MMLU-Pro 核验。"),
    ):
        att=copied(asset,"audits")
        if att:
            versions=[{"version":"本机审计",**att}]
            if identity=="voc-local-reproduction-notes":
                for copy in sorted((ROOT/"assets"/"audits").glob(asset.stem+"*"+asset.suffix)):
                    ref=copy.relative_to(ROOT).as_posix()
                    if ref!=att["localPath"]:
                        versions.append({"version":"历史日志","localPath":ref,"sha256":digest(copy),
                                         "updatedAt":modified(copy)})
            items.append(entry(identity,title,"experiment",summary=detail,status="verified_local",
                               localPath=att["localPath"],updatedAt=att["updatedAt"],
                               dateBasis="本机审计文件修改时间",versions=versions))


def current_independent_run(items, current):
    folder = RUNS / "mmlupro-prompt-batch-independent-fresh"
    state = load(folder / "manifest.json")
    if not state:
        return current, None
    updated = timestamp(state.get("updated"))
    if not updated or state["registration"] != digest(folder / "REGISTRATION.json"):
        return current, None
    candidate = "voc-local-run-mmlupro-prompt-batch-candidate-development"
    detail = f"已提交 {state['states']}／{state['target']} 个配对状态，{state['errors']} 个运行错误。"
    task_status = "running"
    next_text = "完成全部批次后按数据源和种子复审准确率、生成量、含输入总 token 和端到端耗时。"
    blockers = ["首模型的独立验证还在进行。"]
    verified_result = None
    proof_path = folder / "INDEPENDENT_VERIFIED.json"
    if state["status"] == "complete" and proof_path.is_file():
        proof = load(proof_path)
        assert proof["registration"] == state["registration"]
        assert proof["acquisition_sha256"] == digest(folder / "ACQUISITION.json")
        plan = load(folder / "PANEL_PLAN.json")
        primary = plan["primary_comparisons"]
        passes = all(proof["panels"][name]["pass_both_seeds"] for name in primary)
        result_id = "voc-local-prompt-batch-independent-fresh"
        title = "批预算候选 · 406 道独立题同批验收"
        gate_text = "两套主验证集的两个种子均通过门槛。" if passes else "至少一个主验证种子未达到联合门槛。"
        detail = f"已完成 {state['target']} 个配对状态并逐条复审。{gate_text}四道同源题单独作诊断。"
        audit = copied(proof_path, "audits", "mmlupro-prompt-batch-independent-verified.json")
        versions = [{"version": "全量复审", **audit}]
        cost_path = folder / "INDEPENDENT_COST_REPORT.json"
        if cost_path.is_file() and load(cost_path)["verified_sha256"] == audit["sha256"]:
            versions.append({"version": "成本、配对区间与预测误差", **copied(
                cost_path, "audits", "mmlupro-prompt-batch-independent-cost-report.json")})
        paths_path = folder / "POST_EVALUATION_PATHS.json"
        if paths_path.is_file() and load(paths_path)["verified_sha256"] == audit["sha256"]:
            versions.append({"version": "事后分路径诊断", **copied(
                paths_path, "audits", "mmlupro-prompt-batch-independent-path-diagnostics.json")})
        updated = audit["updatedAt"]
        items.append(entry(result_id, title, "experiment", summary=detail, resultSummary=detail,
                           status="verified_independent", updatedAt=updated,
                           dateBasis="独立复审报告生成时间", localPath=audit["localPath"], versions=versions))
        verified_result = dict(itemId=result_id, sourceUrl=None, title=title, summary=detail,
                               lastVerifiedAt=updated, panels=proof["panels"])
        candidate = result_id
        task_status = "complete"
        blockers = [] if passes else [gate_text]
        next_text = ("先在 Qwen3-1.7B 上复现同模型配对对照。"
                     if passes else "依据复审分解准确率和成本的缺口，继续在开发集优化。")
    elif state["status"] == "interrupted":
        task_status = "waiting"
        blockers = ["独立验收已中断，等待从最后一个已提交批次恢复。"]
    elif state["status"] == "complete":
        blockers = ["采集已完成，逐条复审仍在进行。"]
    task = dict(id="voc-task-frozen-controller", projectId="voc", title="冻结批预算策略的独立验收",
                status=task_status, updatedAt=updated, summary=detail, itemId=candidate, sourceUrl=PROGRESS_PAGE)
    tasks = [task if row["id"] == task["id"] else row for row in current.get("tasks", [])]
    if not any(row["id"] == task["id"] for row in tasks):
        tasks.append(task)
    stage = "冻结候选独立验收"
    development_id = "voc-local-run-mmlupro-prompt-batch-candidate-development"
    probe = load(RUNS / "mmlu-author-dev-paired-probe" / "manifest.json", {})
    if verified_result is not None and blockers and probe.get("binding", {}).get("frozen_run") == state["registration"]:
        stage = "独立验收后的分路径优化"
        updated = timestamp(probe.get("updated")) or updated
        detail = (f"MMLU 作者非测试分区的双种子同批开发采集已提交 "
                  f"{probe['states']}／{probe['target']} 个配对状态。")
        probe_id = "voc-local-run-mmlu-author-dev-paired-probe"
        development_id = (probe_id if any(item["id"] == probe_id for item in items)
                          else "voc-local-run-mmlu-author-nontest-development")
        task_status = {"complete": "complete", "interrupted": "waiting"}.get(probe["status"], "running")
        probe_task = dict(id="voc-task-mmlu-selection-development", projectId="voc",
                          title="MMLU 开发题配对采集", status=task_status, updatedAt=updated,
                          summary=detail, itemId=development_id, sourceUrl=None)
        tasks = [row for row in tasks if row["id"] != probe_task["id"]] + [probe_task]
        next_text = "在开发题上按路径定位选择性回退的机会，并核对这项增加的生成成本。"
        comparison = load(RUNS / "mmlu-author-dev-native-replacements" / "manifest.json", {})
        if comparison.get("status") == "complete" and comparison["binding"]["parent"] == digest(
                RUNS / "mmlu-author-dev-paired-probe" / "AUDIT.json"):
            updated = timestamp(comparison.get("updated")) or updated
            development_id = "voc-local-run-mmlu-author-dev-native-replacements"
            detail = (f"低成本动作已完成 {comparison['states']}／{comparison['target']} 个开发状态，"
                      "432 token 读出回放的生成节省为 56.82%／49.53%。")
            tasks.append(dict(id="voc-task-mmlu-cheaper-native", projectId="voc",
                              title="MMLU 低成本动作实测", status="complete", updatedAt=updated,
                              summary=detail, itemId=development_id, sourceUrl=None))
            next_text = "在更大且隔离的开发样本验证 432 token 读出及短档切换，测量整策略成本和准确率。"
        physical = load(RUNS / "mmlu-author-dev-cap432-live" / "manifest.json", {})
        if physical.get("binding", {}).get("previous_registration") == state["registration"]:
            updated = timestamp(physical.get("updated")) or updated
            live_id = "voc-local-run-mmlu-author-dev-cap432-live"
            if any(record["id"] == live_id for record in items):
                development_id = live_id
            live_status = {"complete": "complete", "interrupted": "waiting"}.get(physical["status"], "running")
            detail = (f"432 token 整策略实测已提交 {physical['states']}／{physical['target']} 个开发状态，"
                      f"{physical['errors']} 个运行错误。")
            tasks = [row for row in tasks if row["id"] != "voc-task-mmlu-cap432-live"]
            tasks.append(dict(id="voc-task-mmlu-cap432-live", projectId="voc",
                              title="MMLU 432 token 整策略同批实测", status=live_status, updatedAt=updated,
                              summary=detail, itemId=development_id, sourceUrl=None))
            next_text = "逐种子核对整策略准确率、生成和总 token，结合实测耗时决定是否保留 432 token 档。"
        hybrid = load(RUNS / "tabmwp-schedule-hybrid-development-v1" / "manifest.json", {})
        if hybrid.get("binding", {}).get("fallback_registration") == state["registration"]:
            update = timestamp(hybrid.get("updated")) or updated
            hybrid_id = "voc-local-run-tabmwp-schedule-hybrid-development-v1"
            hybrid_status = {"complete": "complete", "interrupted": "waiting"}.get(hybrid["status"], "running")
            summary = (f"TabMWP CPU 核验和模型回退已提交 {hybrid['states']}／{hybrid['target']} 个开发状态，"
                       f"{hybrid['errors']} 个运行错误。")
            if any(record["id"] == hybrid_id for record in items):
                development_id = hybrid_id
            task_item = hybrid_id if hybrid_status == "complete" else "voc-local-run-tabmwp-schedule-route-preflight"
            tasks = [row for row in tasks if row["id"] != "voc-task-tabmwp-hybrid-live"]
            tasks.append(dict(id="voc-task-tabmwp-hybrid-live", projectId="voc",
                              title="TabMWP 核验和模型回退实测", status=hybrid_status, updatedAt=update,
                              summary=summary, itemId=task_item, sourceUrl=None))
            detail, updated = summary, update
            next_text = "逐种子复核 TabMWP 模型回退的实际费用和准确率，按题源保留开发与独立结果。"
        higher = load(RUNS / "mmlu-author-dev-native608-development" / "manifest.json", {})
        if higher.get("binding", {}).get("fallback_registration") == state["registration"]:
            update = timestamp(higher.get("updated")) or updated
            higher_id = "voc-local-run-mmlu-author-dev-native608-development"
            higher_status = {"complete": "complete", "interrupted": "waiting"}.get(higher["status"], "running")
            summary = (f"608 token 原生路径已提交 {higher['states']}／{higher['target']} 个开发状态，"
                       f"{higher['errors']} 个运行错误。")
            if any(record["id"] == higher_id for record in items):
                development_id = higher_id
            task_item = higher_id if higher_status == "complete" else "voc-local-run-mmlu-author-dev-cap432-live"
            tasks = [row for row in tasks if row["id"] != "voc-task-mmlu-native608"]
            tasks.append(dict(id="voc-task-mmlu-native608", projectId="voc",
                              title="MMLU 截断题的 608 token 实测", status=higher_status, updatedAt=update,
                              summary=summary, itemId=task_item, sourceUrl=None))
            detail, updated = summary, update
            next_text = ("在开发题上比较选择性续写和低成本核验，准备 CUDA 计费与终止迁移。"
                         if higher_status == "complete" else
                         "核对截断路径上的准确率恢复和生成预算，再决定是否进入新的独立验收。")
        cuda_queue = load(RUNS / "cuda-numeric-readout-preflight" / "QUEUE.json", {})
        if cuda_queue.get("url") and not cuda_queue["lease_acquired"]:
            update = timestamp(cuda_queue.get("created_at")) or updated
            cuda_id = "voc-local-run-cuda-numeric-readout-preflight"
            tasks = [row for row in tasks if row["id"] != "voc-task-cuda-preflight"]
            tasks.append(dict(id="voc-task-cuda-preflight", projectId="voc", title="Panfeng CUDA 预检",
                              status="waiting",updatedAt=update,summary="预检包已通过 CPU 冒烟，已登记共享队列。",
                              itemId=cuda_id,sourceUrl=cuda_queue["url"]))
            if update and (not updated or update > updated):
                detail, updated = "固定权重的 Torch CPU 预检已完成。CUDA 预检在共享队列等待交接。", update
                development_id = cuda_id
                next_text = "在开发题上验证更有区分度的回退信号，并按共享队列做 CUDA 停止与计费复验。"
        transfer_path = RUNS / "mmlu-author-dev-blind-acceptance-transfer" / "AUDIT.json"
        transfer = load(transfer_path, {})
        if transfer.get("transfer_cases") == 43:
            transfer_id = "voc-local-run-mmlu-author-dev-blind-acceptance-transfer"
            update = modified(transfer_path)
            summary = "MMLU 分歧采纳规则已完成跨来源复验。两种子保留 45／56 道正确。"
            tasks = [row for row in tasks if row["id"] != "voc-task-mmlu-recourse-transfer"]
            tasks.append(dict(id="voc-task-mmlu-recourse-transfer",projectId="voc",title="MMLU 回退采纳跨来源复验",
                              status="complete",updatedAt=update,summary=summary,itemId=transfer_id,sourceUrl=None))
            if update and (not updated or update > updated):
                detail,updated,development_id = summary,update,transfer_id
                next_text = "比较两档独立求解的分歧证据，并按共享队列核验 CUDA。"
        ranking_path = RUNS / "mmlu-author-dev-rank-recourse-cross-source" / "AUDIT.json"
        ranking = load(ranking_path, {})
        if ranking.get("result", {}).get("target"):
            ranking_id = "voc-local-run-mmlu-author-dev-rank-recourse-cross-source"
            update = modified(ranking_path)
            summary = "跨来源排序达到 48／55 道正确，首种子距离开发门槛还差 3 题。"
            tasks = [row for row in tasks if row["id"] != "voc-task-recourse-cross-source"]
            tasks.append(dict(id="voc-task-recourse-cross-source",projectId="voc",title="MMLU 选项排序跨来源复验",
                              status="complete",updatedAt=update,summary=summary,itemId=ranking_id,sourceUrl=None))
            if update and (not updated or update > updated):
                detail,updated,development_id = summary,update,ranking_id
                next_text = "在开发题上核对互补回退路径，按共享队列完成 CUDA 验证。"
        fusion_path = RUNS / "mmlu-author-dev-blind-fusion-cross-source" / "AUDIT.json"
        fusion = load(fusion_path, {})
        if fusion.get("experiments", {}).get("112", {}).get("target"):
            fusion_id = "voc-local-run-mmlu-author-dev-blind-fusion-cross-source"
            update = modified(fusion_path)
            summary = ("112 token 融合在 96 题开发回放上达到双种子点门槛，答对 51／57 题。"
                       "477 留源仍退步，正式独立验收尚未开启。")
            tasks.append(dict(id="voc-task-blind-fusion-transfer",projectId="voc",title="MMLU 独立短解选项融合",
                              status="complete",updatedAt=update,summary=summary,itemId=fusion_id,sourceUrl=None))
            if update and (not updated or update > updated):
                detail,updated,development_id = summary,update,fusion_id
                next_text = "用此前未跑过的开发题复验 112 档，并按共享队列完成 CUDA 预检。"
        replication=RUNS/"mmlu-author-dev-blind-fusion-replication"
        if (replication/"metal"/"manifest.json").is_file():
            summary,phase,update=metal_fusion_progress(replication)
            identity="voc-local-run-mmlu-author-dev-blind-fusion-replication"
            tasks.append(dict(id="voc-task-metal-fusion-replication",projectId="voc",title="Metal · 新开发组 96 题双种子实测",
                              status=phase,updatedAt=update,summary=summary,itemId=identity,sourceUrl=None))
            if update and (not updated or update > updated):
                detail,updated,development_id=summary,update,identity
                next_text="按共享排期核对 CUDA 停止与计费；独立验收沿用预登记条件。"
        cuda_fusion_path = RUNS / "cuda-blind-fusion-transport" / "AUDIT.json"
        cuda_fusion = load(cuda_fusion_path, {})
        disposition=load(cuda_fusion_path.with_name("QUEUE_DISPOSITION.json"),{})
        if cuda_fusion.get("queue", {}).get("url") and disposition.get("status")!="withdrawn":
            tasks.append(dict(id="voc-task-blind-fusion-cuda",projectId="voc",title="Panfeng 112 token 融合开发复验",
                              status="queued",updatedAt=modified(cuda_fusion_path),
                              summary="96 题双种子三策略包已核验。预计 25 分钟，先做 CUDA 停止与计费预检。",
                              itemId="voc-local-run-cuda-blind-fusion-transport",
                              sourceUrl=cuda_fusion["queue"]["url"]))
        follow=RUNS/"mmlu-author-unused-direct-fallback"/"TRANSPORT.json"
        transfer=load(follow,{})
        if transfer.get("queue") and load(follow.with_name("QUEUE_DISPOSITION.json"),{}).get("status")!="withdrawn":
            summary="直接数值短答后复算 Original70，在已看过的 96 题上分支合成答对 54／59 题、生成节省 58.62%／56.60%。另 96 道开发题已冻结，等待单卡实测。"
            update=modified(follow)
            identity="voc-local-run-mmlu-author-dev-direct-short-fallback"
            tasks.append(dict(id="voc-task-direct-short-development",projectId="voc",title="Panfeng · 新 96 题直接短答复算验证",
                              status="queued",updatedAt=update,summary=summary,itemId="voc-local-run-mmlu-author-unused-direct-fallback",sourceUrl=transfer["queue"]))
            if update and (not updated or update>updated):
                detail,updated,development_id=summary,update,identity
                next_text="核实 Panfeng 空闲后先做停止和计费预检，再跑两策略同卡对照。"
        direct=direct_fallback_progress(RUNS/"mmlu-author-unused-direct-fallback")
        if direct:
            summary,phase,update=direct
            identity="voc-local-run-mmlu-author-unused-direct-fallback"
            tasks.append(dict(id="voc-task-direct-short-metal",projectId="voc",title="Metal · 另 96 道开发题双种子在线验证",
                              status=phase,updatedAt=update,summary=summary,itemId=identity,sourceUrl=None))
            if update and (not updated or update>updated):
                detail,updated,development_id=summary,update,identity
                next_text=("准确率未过门槛。继续在开发题查找可迁移的动作选择依据，105 道独立题封存。" if phase=="complete" and not load(RUNS/"mmlu-author-unused-direct-fallback"/"metal"/"RECONCILED.json",{}).get("pass_both_seeds") else "按两个种子的准确率和完整生成账单决定独立验收资格，核对同机总 token 与用时。")
    arc_dir=RUNS/"arc-original-action-at-gate"
    gate=load(RUNS/"native-thinking-end-development"/"AUDIT.json",{})
    original=load(arc_dir/"AUDIT.json",{})
    if gate and original:
        identity="voc-local-run-arc-original-action-at-gate"
        counts=lambda rows:"／".join(str(rows[s]["correct"]) for s in ("103303","103307"))
        summary=(f"提前停止后直接读出，ARC Challenge 答对 {counts(gate['by_panel']['ARC-Challenge'])}，"
                 f"Easy 答对 {counts(gate['by_panel']['ARC-Easy'])}。同状态执行原版 Q 动作后分别为 "
                 f"{counts(original['by_panel']['ARC-Challenge'])} 和 {counts(original['by_panel']['ARC-Easy'])}。"
                 "两个来源的原对照分别为 18／18 和 6／7。")
        stamp=max(modified(f) for f in arc_dir.glob("*.json"))
        tasks.append(dict(id="voc-task-arc-action-audit",projectId="voc",title="ARC 作者训练题 · 提前作答与原版 Q 终答",
                          status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            detail,updated,development_id=summary,stamp,identity
            next_text="优先扩充跨题目的动作收益训练证据；105 道独立题继续封存。"
    live_short=RUNS/"first-short-transfer-development"/"live"/"AUDIT.json"
    short_repair=RUNS/"first-short-repair-development"/"PAIRED_VALUE_TRANSFER.json"
    if live_short.is_file() and short_repair.is_file():
        identity="voc-local-run-first-short-repair-development"
        stamp=max(modified(live_short),modified(short_repair))
        summary="32 题按收益复算实跑，两种子各少答对 7 题，生成 token 各节省 82.03% 和 82.54%。沿用首答的短复核扩大了 ARC-Challenge 的事后上限，跨组五头策略回放只答对 17／11，对照为 18／18。"
        tasks.append(dict(id="voc-task-short-repair",projectId="voc",title="短解后复算与局部复核",status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    hidden=RUNS/"short-draft-hidden-value-development"/"AUDIT.json"
    adoption=RUNS/"first-short-repair-development"/"ADOPTION_TRANSFER.json"
    if hidden.is_file() and adoption.is_file():
        identity="voc-local-run-short-draft-hidden-value-development"
        stamp=max(modified(hidden),modified(adoption))
        summary="188 个开发状态已核验。ARC-Challenge 的隐藏表示选择回放答对 15／11，批内选择为 16／13；允许复核后再采纳或重算为 18／13，但两个种子均超出半数生成预算。"
        tasks.append(dict(id="voc-task-short-draft-decision",projectId="voc",title="短解后的动作价值与采纳",status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    repeats=RUNS/"same-draft-repair-repeats-development"/"CONSENSUS_REPLAY.json"
    legacy=RUNS/"first-short-repair-development"/"LEGACY_RISK_TRANSFER.json"
    if repeats.is_file() and legacy.is_file():
        identity="voc-local-run-same-draft-repair-repeats-development"
        stamp=max(modified(repeats),modified(legacy))
        summary="固定首答后新增 153 次复核。三次平均收益训练未改善留题表现，多次复核仍未追平 Original70。旧 485 题辅助预测在 ARC-Challenge 留组答对 17／11，对照 18／18。"
        tasks.append(dict(id="voc-task-repeat-and-transfer",projectId="voc",title="重复复核与历史收益迁移",status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    entry_report=RUNS/"first-short-repair-development"/"ENTRY_SHORT_ROUTING.json"
    bound=RUNS/"same-draft-repair-repeats-development"/"REPLICATED_MENU_BOUND.json"
    if entry_report.is_file() and bound.is_file():
        identity="voc-local-run-first-short-repair-development"
        stamp=max(modified(entry_report),modified(bound))
        summary="23 道 ARC-Challenge 开发题，四次复核均值下事后选动作可在半数预算内超过 18／18 的对照。题面入口分流留组回放实际答对 16／14，两种子均超过预算。"
        tasks.append(dict(id="voc-task-entry-short",projectId="voc",title="题面分流与动作预算上限",status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    extension=RUNS/"additional-short-repair-development"/"ELIGIBILITY_TRANSFER.json"
    if extension.is_file():
        identity="voc-local-run-additional-short-repair-development"
        stamp=modified(extension)
        summary="两组 MMLU 开发题各新增 16 道配对动作。五头模型从 64 道扩到 96 道训练，ARC-Challenge 两个种子仍答对 17／11，对照 18／18。"
        tasks.append(dict(id="voc-task-additional-short-pairs",projectId="voc",title="不同题的配对动作扩充",status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    capped=RUNS/"short-draft-continuation-development"
    if (capped/"ACTION_VALUE.json").is_file() and (capped/"third-segment/AUDIT.json").is_file():
        identity="voc-local-run-short-draft-continuation-development"
        stamp=max(modified(capped/"ACTION_VALUE.json"),modified(capped/"third-segment/AUDIT.json"))
        summary="沿原短答续写使 ARC-Challenge 四动作回放从 17／11 提高到 18／12，对照为 18／18。第二种子达到 19 题的事后最低生成量为 4,536，实际策略花费 3,575。"
        tasks.append(dict(id="voc-task-short-continuation",projectId="voc",title="截断后续写与动作预算",status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    source_comparison=RUNS/"short-draft-continuation-development"/"MATCHED_EXTENSION_SOURCES.json"
    continuation_package=RUNS/"mmlu-next-action-training"/"CAPPED_ACTION_TRANSPORT.json"
    if source_comparison.is_file() and continuation_package.is_file():
        identity="voc-local-run-short-draft-continuation-development"
        stamp=max(modified(source_comparison),modified(continuation_package))
        summary="相同价格下，配对排序在 ARC-Challenge 留组答对 17／11，回归为 18／12。等量同来源训练题未稳定改善。已用旧题核验续写附加包。"
        tasks.append(dict(id="voc-task-ranking-transfer",projectId="voc",title="动作排序与续写训练来源",status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    legacy_transitions=RUNS/"short-draft-continuation-development"/"NATIVE_TRANSITION_GAINS.json"
    if legacy_transitions.is_file():
        identity="voc-local-run-short-draft-continuation-development"
        stamp=modified(legacy_transitions)
        summary="历史 485 题里有 432 道不同题可比较早晚读出。另一历史组训练的条件规则少续写 51 次、净多答对 1 道。ARC-Challenge 迁移仍未达到双种子门槛。"
        tasks.append(dict(id="voc-task-legacy-continuation",projectId="voc",title="历史续写的配对收益迁移",status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    entry_transfer=RUNS/"short-draft-continuation-development"/"COMMON_ENTRY_TRANSFER.json"
    if entry_transfer.is_file():
        identity="voc-local-run-short-draft-continuation-development"
        stamp=modified(entry_transfer)
        summary="23 道 ARC-Challenge 开发题上，事后按题选动作至少需替换 13 题才能同时过线。题面模型可答对 19／19，但该价格只节省 12.80%／9.96% 生成。训练内选价为 17／11。"
        tasks.append(dict(id="voc-task-common-entry",projectId="voc",title="题面分流、动作替换与成本上限",status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    rotation=RUNS/"short-option-rotation-development"/"live-complete"/"VERIFIED.json"
    if rotation.is_file():
        identity="voc-local-run-short-option-rotation-development"
        stamp=modified(rotation)
        summary="23 道 ARC-Challenge 开发题已完成六批整策略实跑。正确数 19／18，对照 18／18；生成分别省 63.37%／54.60%，实测 27.89／29.76 秒。"
        tasks.append(dict(id="voc-task-native-dispute",projectId="voc",title="原生早停与题面答案分歧",status="complete",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    transfer_audit=RUNS/"short-option-rotation-development"/"mmlu-transfer"/"ALTERNATIVE_OVERLAP.json"
    if transfer_audit.is_file():
        identity="voc-local-run-short-option-rotation-development"
        stamp=modified(transfer_audit)
        summary="两组各 48 道未进入拟合的 MMLU 开发题上，冻结策略答对 21／26、21／20，对照 23／25、28／29。四组均省逾 70% 生成。新组第二种子在完整检查点再选动作的半预算上限仅 28，目标 30。正在核对提前分流的替代路径。"
        tasks.append(dict(id="voc-task-mmlu-early-routing",projectId="voc",title="MMLU 跨题复查与提前选动作",status="in_progress",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    short_transfer=RUNS/"short-option-rotation-development"/"mmlu-transfer"/"science-training"/"sciq"/"word-numbers"/"entry-q-live"/"VERIFIED.json"
    if short_transfer.is_file():
        identity="voc-local-run-short-option-rotation-development"
        stamp=modified(short_transfer)
        summary="固定追加最多 16 个推理 token 在 SciQ 26 道开发题双种子达标，生成少 67.14%／65.71%；ARC-Challenge 两次打平。138 道训练题四动作 Q 已冻结并完成三组真实分流，SciQ 14／15 对 12／15，ARC-Challenge 14／14 对 18／18。ARC 中 14／23 道选了短答。优先增加覆盖该题型的训练数据。105 道独立题继续封存。"
        expanded=short_transfer.parents[3]/"range-training-mixed"/"live"/"VERIFIED.json"
        if expanded.is_file():
            result=load(expanded,{})["by_panel"]
            arc=result["ARC-Challenge"]
            a,b=[arc[s] for s in ("103303","103307")]
            stamp=modified(expanded)
            summary=(f"170 道训练题拟合的四动作 Q 已完成三个开发组的 112 份实跑。ARC-Challenge 23 题答对 {a['hits']}／{b['hits']}，"
                     f"Original70 为 {a['baseline_hits']}／{b['baseline_hits']}，生成节省 {a['gen_saving_pct']:.2f}%／{b['gen_saving_pct']:.2f}%。"
                     "完整账单、动作变更、耗时和配对区间见本项版本。105 道独立题继续封存。")
        stream=short_transfer.parents[3]/"original-stream-review"
        refit=stream/"gain-replicates"/"REFIT.json"
        if refit.is_file() and (stream/"reuse-live"/"VERIFIED.json").is_file():
            stamp=modified(refit)
            summary=("112 条预算策略实跑中，SciQ 正确数 13／17 对 12／15，生成节省 49.88%／46.77%。"
                     "ARC-Challenge 为 13／9 对 18／18。16 道训练题完成 128 条同状态配对续写，"
                     "按题留出时四次回报均值未提高 Q 的平均正确数。下一步核查短续写后的终答选择。105 道独立题继续封存。")
        final_source=short_transfer.parents[3]/"range-training-mixed"/"RESUME16_FINAL_SOURCE.json"
        if final_source.is_file():
            stamp=modified(final_source)
            summary=summary.replace("下一步核查短续写后的终答选择。", "170 道训练题再拟合短续写的终答读出，按题留折由 94／90 降至 90／88。下一步在训练题实测竞争选项比较。")
        pair_review=short_transfer.parents[3]/"range-training-mixed"/"pair-read"/"AUDIT.json"
        if pair_review.is_file():
            stamp=modified(pair_review)
            summary=summary.replace("下一步在训练题实测竞争选项比较。", "32 道训练题实测两种顺序的两选项复核，16／16 降至 14／13。下一步核对原版独有正确答案在推理轨迹中何时出现。")
        paired_source=short_transfer.parents[3]/"range-training-mixed"/"original-pairs"/"stratified"/"live"/"VERIFIED.json"
        if paired_source.is_file():
            stamp=modified(paired_source)
            summary='47 道作者训练题已有 Original70 与固定短续写的双种子配对回报。原有 8 题，本轮另补 16 道同窗口双策略实跑和 23 道分层抽取的 Original70 对照。按来源和短策略两种子正确数分层，用纳入概率还原总体权重。两组 ARC 开发题共 120 份同窗输出。ARC-Challenge 为 17/17 正确（原版 18/18，各 23 题），生成节省 52.82%/43.79%。ARC-Easy 为 4/4（原版 6/7，各 7 题）。 105 道独立题仍封存，第二模型等待单模型验收。' 
        tail=paired_source.parents[1]/"capped-tail"
        policy=tail/"PURCHASE_FROZEN.json"
        if policy.is_file():
            release="native-answer-"+digest(policy)[:12]
            stamp=modified(policy)
            summary=f"{release} · 47 道配对训练题上，128 个推理 token 后允许自然终答 160 个 token，救回了预选 6 题的两个种子。冻结分差策略后测量新 MathQA 与已暴露科学开发题。"
            for report in [tail/"prospective-math/live/VERIFIED.json",tail/"science-live/VERIFIED.json"]:
                if report.is_file():
                    stamp=max(stamp,modified(report))
                    for panel,by_seed in load(report,{})["by_panel"].items():
                        rows=[by_seed[str(seed)] for seed in (103303,103307)]
                        counts=lambda arm:"／".join(str(row[arm][0]) for row in rows)
                        summary+=f" {panel} 每种子 {rows[0]['n']} 题，候选 {counts('candidate')}，原版 {counts('original')}。"
            transport=tail/"budget-split"/"ALLOCATION_TRANSFER.json"
            if transport.is_file():
                stamp=max(stamp,modified(transport))
                summary+=" 同为 224-token 上限，缩短初始推理在 47 题多答对 5／4 题，在另 96 道 MMLU 训练题少答对 6／5 题。已按来源留出检查动作选择器。"
            allocation=tail/"budget-split"/"source-q"
            if (allocation/"HELD_SOURCE.json").is_file():
                rid="allocation-q-"+digest(allocation/"FROZEN.json")[:12]
                stamp=max(stamp,modified(allocation/"HELD_SOURCE.json"))
                summary+=f" {rid} 用 143 道训练题拟合。整组留出 47 题时答对 31／29（原版 28／27），留出 96 道 MMLU 时为 44／50（原版 51／58）。"
                result=allocation/"live"/"VERIFIED.json"
                if result.is_file():
                    stamp=max(stamp,modified(result))
                    for panel,ss in load(result,{})["by_panel"].items():
                        hits="／".join(str(ss[str(seed)]["candidate"][0]) for seed in (103303,103307))
                        summary+=f" {panel} 开发实跑 {hits}。"
                menu=allocation/"alternatives"/"EXTENDED_MENU.json"
                if menu.is_file():
                    stamp=max(stamp,modified(menu))
                    summary+=" 两动作的事后选择仅在 SciQ 可过双种子门槛；加入原版及已有短策略后，MathQA、ARC-Challenge 和 SciQ 有可行组合。下一步学习何时调用不同动作。"

            common=tail/"budget-split"/"common-menu"
            if (common/"live/VERIFIED.json").is_file():
                stamp=max(stamp,modified(common/"live/VERIFIED.json"))
                rid="common-menu-"+digest(common/"FROZEN.json")[:12]
                summary=f"{rid} · 排除 48 道曾训练固定短读出器的 MMLU 题，余下 95 题有四动作配对回报。训练后在 80 道开发题实际执行 160 次，选完整原版 0 次。"
                for panel,ss in load(common/"live/VERIFIED.json",{})["by_panel"].items():
                    hits="／".join(str(ss[str(s)]["candidate"][0]) for s in (103303,103307))
                    base="／".join(str(ss[str(s)]["original"][0]) for s in (103303,103307))
                    summary+=f" {panel} 答对 {hits}，对照 {base}。"
                program=common/"program-check"/"RESULT.json"
                if program.is_file():
                    stamp=max(stamp,modified(program))
                    summary+=" 在新抽 96 道 MathQA 训练题上，去重程序接了 20 题，答对 16 题。"
                for path in (common/"program-check"/"paired"/"AUDIT.json",common/"passage"/"AUDIT.json"):
                    if path.is_file():stamp=max(stamp,modified(path))
                replication=common/"program-check"/"replication384"/"AUDIT.json"
                if replication.is_file():
                    stamp=max(stamp,modified(replication))
                    summary+=" 另 384 道前瞻训练题，程序答对所接 77 题中的 66 题。多模板 34/40，单模板 32/37。下一步核查弃答后的算力分配。"

            budget = common / "program-check" / "prospective-budget32"
            if (budget / "FROZEN.json").is_file():
                rid = "abstention-budget-" + digest(budget / "FROZEN.json")[:12]
                stamp = max(stamp, modified(budget / "FROZEN.json"))
                summary = (f"{rid} · 两组共 48 道 MathQA 五选项题用于训练。另抽 32 道前瞻开发题，"
                           "按批比较原版、固定短答、学习分配与相同配额的题号分配。")
                verified = budget / "live" / "VERIFIED.json"
                if verified.is_file():
                    stamp = max(stamp, modified(verified))
                    for seed, result in load(verified, {})["by_seed"].items():
                        old = result["totals"]["original"]
                        new = result["totals"]["learned"]
                        summary += f" {seed} 正确数 {old[0]}→{new[0]}，生成节省 {100*(1-new[1]/old[1]):.1f}%。"
                    training = budget / "archive896" / "paired-training256" / "HEADS.json"
                    if training.is_file():
                        stamp = max(stamp, modified(training))
                        summary += " 另 256 道历史题中复算 512 个原 Q 决策全部匹配；五头信息加入后按题留出 127／123，对照 157／158。"
                    cohort = training.parent
                    experiment = cohort / "mixed-budget/extra-source/expression-adapter"
                    result_path = experiment / "extended/TRANSFER.json"
                    if result_path.is_file():
                        stamp = modified(result_path)
                        result = load(result_path,{})["grid"]["retrieval-448"]["result"]
                        a,b = result["totals"]
                        summary = (f"expression-7e52b09b5e4b。2,764 道作者训练题学习短算式。"
                                   f"在 270 道开发题选择程序优先、检索算式、其余限长 448 的规则。"
                                   f"原 351 道开发题两个种子答对 {a[0]}／{b[0]}，原版为 221／223。"
                                   f"生成 {a[1]:,}／{b[1]:,}，含输入总量 {a[2]:,}／{b[2]:,}。"
                                   "这组结果是组件回放。")
                        pilot = experiment / "live16/AUDIT.json"
                        if pilot.is_file():
                            stamp = max(stamp,modified(pilot))
                            for seed,arms in load(pilot,{})["seeds"].items():
                                ref,new = arms["original"],arms["candidate"]
                                summary += f" 另 16 题整策略实跑，{seed} 正确数 {ref[0]}→{new[0]}，耗时 {ref[3]:.1f}→{new[3]:.1f} 秒。"
                        reserved = experiment / "reserved-transfer/AUDIT.json"
                        if reserved.is_file():
                            aggregate = load(reserved,{})["scopes"]["combined"]
                            a,b = aggregate["totals"]
                            version = "calibrated-action-" + digest(reserved.with_name("FROZEN.json"))[:12]
                            summary = (f"{version}。先对完整配置冻结，再取得 128 道预留模型分支题的新读出，加上 47 道不同题族的程序题。"
                                       f"两个种子正确数 {a[0]}／{b[0]}，Original70 为 106／107。生成节省 54.58%／48.46%，"
                                       "含输入总量节省 27.55%／21.41%。175 道是历史题的新策略回放。第二种子距半数预算差 2,353 token。")
                            stamp = max(stamp,modified(reserved))
                            live = reserved.parent / "live16/AUDIT.json"
                            if live.is_file():
                                stamp = max(stamp,modified(live))
                                for seed,arms in load(live,{})["seeds"].items():
                                    ref,new = arms["original"],arms["candidate"]
                                    summary += f" 其中 16 题整策略实跑，{seed} 正确数 {ref[0]}→{new[0]}，耗时 {ref[3]:.1f}→{new[3]:.1f} 秒。"
                            forecast = experiment / "batch-forecast/state/AUDIT.json"
                            if forecast.is_file():
                                stamp = max(stamp,modified(forecast))
                                summary += " 在另外的 351 道开发题上，原版每批生成量预测 WAPE 为 21.87%／22.84%（使用已付费的推理状态）。"
                            release = experiment / "stop-release/value/conservative/transfer175/AUDIT.json"
                            if release.is_file():
                                measured = load(release,{})["result"]["totals"]
                                summary = (f"在 192 个终答 token 后预测继续生成的收益，对少量题提前结束。"
                                           f"175 道已曝光迁移题两个种子答对 {measured[0][0]}／{measured[1][0]}，原版为 106／107。"
                                           f"生成 {measured[0][1]:,}／{measured[1][1]:,}，含输入总量 {measured[0][2]:,}／{measured[1][2]:,}。第二种子超出半数生成预算 1,713 token。")
                                stamp = max(stamp,modified(release))
                            science = experiment / "science-transfer/AUDIT.json"
                            if science.is_file():
                                stamp = max(stamp,modified(science))
                                for panel,measure in load(science,{})["panels"].items():
                                    base = measure["paired"]["reference"]
                                    new = measure["paired"]["totals"]
                                    summary += f" {panel} 的 {measure['n']} 道开发题实跑沿用冻结 512／448 规则，正确数 {base[0][0]}／{base[1][0]} → {new[0][0]}／{new[1][0]}。"
                            author = experiment / "science-prefix/author64/purchase/AUDIT.json"
                            if author.is_file():
                                stamp = max(stamp,modified(author))
                                source = load(author,{})["results"]["source_held_form"]
                                bought = source["purchases"]
                                summary += f" 47 道作者训练题按来源留出后只买了 {bought[0]}／{bought[1]} 次原版，64-token 早答正确数为 18／20，对照 28／27。"
                            reserve = experiment / "native-reserve"
                            for file, size in (("SOURCE.json",270),("TRANSFER.json",351),("TRANSFER175.json",175)):
                                measured = reserve / file
                                if measured.is_file():
                                    report = load(measured,{})["result"]
                                    chosen, base = report["totals"],report["reference"]
                                    summary += (f" 为成本波动预留额度后，{size} 道已曝光开发题的正确数为 {chosen[0][0]}／{chosen[1][0]}"
                                                f"（原版 {base[0][0]}／{base[1][0]}），生成 {chosen[0][1]:,}／{chosen[1][1]:,}。")
                                    stamp = max(stamp,modified(measured))
                            verifier = experiment / "option-adapter/verifier"
                            validation = verifier / "evaluation/AUDIT.json"
                            if validation.is_file():
                                result = load(validation,{})["panels"]["transfer175"]["result"]
                                paired_totals = result["totals"]
                                summary = (f"逐个数值核验的冻结开发候选在 175 道已曝光 MathQA 上答对 {paired_totals[0][0]}／{paired_totals[1][0]}，原版 106／107。"
                                           f"生成 {paired_totals[0][1]:,}／{paired_totals[1][1]:,}，含输入 {paired_totals[0][2]:,}／{paired_totals[1][2]:,}。"
                                           "这组组件回放的两个种子均过线。")
                                stamp = max(stamp,modified(validation))
                                for scope in ("math16","science"):
                                    live = verifier / ("live-"+scope) / "AUDIT.json"
                                    if live.is_file():
                                        stamp = max(stamp,modified(live))
                                        for panel,res in load(live,{})["panels"].items():
                                            after,base = res["paired"]["totals"],res["paired"]["reference"]
                                            summary += (f" {panel} {res['n']} 道开发题的整策略实跑为 {after[0][0]}／{after[1][0]}，"
                                                        f"原版 {base[0][0]}／{base[1][0]}。")
                else:
                    summary += " 已冻结策略，正在实跑。"
            summary+=" 105 道独立验收题继续封存。"
        tasks.append(dict(id="voc-task-short-text-transfer",projectId="voc",title="短答分流成本与科学推理题迁移",status="in_progress",updatedAt=stamp,summary=summary,itemId=identity,sourceUrl=None))
        if not updated or stamp>updated:
            updated,detail,development_id=stamp,summary,identity
    future=RUNS/"mmlu-next-action-training"/"TRANSPORT.json"
    transfer=load(future,{})
    if transfer.get("queue_url") and transfer.get("status")=="queued":
        tasks.append(dict(id="voc-task-action-training-phase1",projectId="voc",title="Panfeng · 128 题动作训练第一阶段",
                          status="queued",updatedAt=modified(future),summary="128 题双种子，三个动作共 768 份输出；已有旧题 CPU 运行回执。等待停止与计费预检及共享租约。",
                          itemId="voc-local-run-mmlu-next-action-training",sourceUrl=transfer["queue_url"]))
        next_text="首批 128 题的三动作任务已登记共享 GPU 队列。核实空闲、预检和租约后采集动作收益。"
    if "abstention-budget-" in detail:
        next_text="下一步优先在训练题上学习有中间运算可核实的短终答，检验能否挽回强制早停损失的正确题。128 道迁移题的新读出等待训练筛选。共享卡的停止与计费预检继续按原队列安排。"
    if "expression-7e52b09b5e4b" in detail:
        next_text="检查原生限长分支在哪些题上失去原版正确答案，优先在训练题验证廉价的续写信号。128 道新读出和 105 道正式题保持封存。"
    if "calibrated-action-" in detail:
        next_text="用其他开发训练题校准每批生成预算，优先降低长尾成本，并核对保住的正确题。105 道正式题仍依协议封存。"
    if "175 道已曝光迁移题" in detail:
        next_text="核对逐候选打分在科学题的实际采纳率，用训练分割比较更低输入成本的短答。正式 105 题继续封存。"
    return {**current, "stage": stage, "currentWork": detail,
            "updatedAt": updated, "latestDevelopmentId": development_id,
            "blockers": blockers, "next": next_text, "tasks": tasks}, verified_result


def prepare_home(items,recent):
    nav=source("notion-navigation.json",{})
    current=source("work-status.json",{})
    current,batch_result=current_independent_run(items,current)
    manual = current.get("manualStatus",{})
    if manual.get("active"):  # explicit current status written by the project AI (overrides run-derived narrative)
        current.update(stage=manual["stage"],currentWork=manual["work"],next=manual["next"],
                       blockers=manual.get("blockers",[]),updatedAt=manual["at"])
    pause = current.get("researchPause",{})
    if pause.get("active"):
        current.update(stage="研究暂停",currentWork=pause["work"],next=pause["next"],updatedAt=pause["at"])
        for task in current["tasks"]:
            if task["status"] in {"running","in_progress","queued"} or task["id"]=="voc-task-cuda-preflight":
                task.update(status="waiting",updatedAt=pause["at"])
                if task["id"] in {"voc-task-action-training-phase1","voc-task-cuda-preflight"}:
                    task["summary"]="按用户要求撤回本次 GPU 排期。进度 0%，等待恢复。"
    ids={row["id"] for row in items}
    audit=load(RUNS/"mmlupro-477-route-confirmation"/"AUDIT.json",{})
    monitor=load(RUNS/"mmlupro-477-route-confirmation"/"manifest.json",{})
    paper=next(row for row in items if row["id"]=="voc-paper-v75")
    progress_stamps=[i["updatedAt"] for i in items if i["status"] in
                     ("development","verified_independent","verified_local") and i["updatedAt"]]
    last_progress=max(progress_stamps, key=datetime.fromisoformat, default=timestamp(monitor.get("updated")))
    home={
        "schemaVersion":1,"project":PROJECT,"projectId":"voc","timeZone":str(TZ),
        "title":"VoC · 研究工作台","currentNotionHome":nav.get("home",{}).get("sourceUrl"),
        "pinnedIds":[identity for identity in (
            "voc-replay-leaderboard",
            "voc-method-v68",
            "voc-method-20261130",
            "voc-best-viz-20261129",
            "voc-report-laws-20261129",
            "voc-report-afternoon-20261128",
            "voc-report-night-20261128",
            "voc-method-architecture",
            "voc-report-p51-leaderboard-20261124",
            batch_result["itemId"] if batch_result else (recent["id"] if recent else None),
            "voc-paper-v75","voc-figure-01") if identity in ids],
        "tasks":current.get("tasks",[]),
        "progress":{
            "lastVerifiedAt":last_progress,"stage":current.get("stage","单模型优化与独立验证"),
            "updatedAt":current.get("updatedAt",last_progress),
            "currentWork":current.get("currentWork","继续检查已完成的同批组结果和动作成本。"),
            "blockers":current.get("blockers",["双种子准确率与生成成本门槛尚未达成。"]),
            "next":current.get("next","在已暴露开发题上优化并冻结候选，随后进行独立实测。"),
            "sourceUrl":PROGRESS_PAGE,"localSummaryId":"voc-local-reproduction-notes",
            "latestDevelopmentId":current.get("latestDevelopmentId"),
        },
        "latestVerifiedResult":batch_result or {
            "itemId":recent["id"] if recent else None,"sourceUrl":CONFIRMATION_PAGE,
            "title":"477 道 MMLU-Pro 双种子独立验证",
            "summary":"1,908 条输出重判，0 个运行错误。合计准确率 −3.35 个百分点，完整生成 −33.73%、总 token −17.32%、实测耗时 −14.91%。两种子均未达到联合门槛。",
            "metrics":audit.get("pooled"),"bySeed":audit.get("comparisons_vs_original70"),
            "lastVerifiedAt":timestamp(monitor.get("updated")),
        },
        "visualizations":{
            "latestItemId":"voc-replay-option-order" if "voc-replay-option-order" in ids else "voc-replay-stop-release" if "voc-replay-stop-release" in ids else "voc-replay-calibrated" if "voc-replay-calibrated" in ids else "voc-replay-expression" if "voc-replay-expression" in ids else "voc-replay-mixed-budget" if "voc-replay-mixed-budget" in ids else "voc-replay-abstention-budget" if "voc-replay-abstention-budget" in ids else "voc-replay-native-answer" if "voc-replay-native-answer" in ids else "voc-figure-02","projectFlowchartId":"voc-figure-01",
            "historyCategory":"figure","reviewSiteHistoryId":"voc-review-web-history","sourceUrl":FIGURE_SITE,
        },
        "paper":{
            "state":"匿名工作稿","version":"v75 · 20 页阅读稿","publishedDate":paper["publishedDate"],
            "updatedAt":paper["updatedAt"],"itemId":paper["id"],"localPath":paper["localPath"],
            "sourceUrl":PAPER_PAGE,"historyCategory":"paper",
        },
        "publishedHistory":{"manifest":"manifest.json","sectionId":"history","sourceUrl":HISTORY_PAGE},
        "navigation":[*([{"title":"总排行榜（12-01 更新：全部方法 + 基线 + 相关论文）","entryId":"voc-replay-leaderboard"}] if "voc-replay-leaderboard" in ids else []),*([{"title":"v68 方法详解（每个答案 token 决策；含四个动作 v68b）","entryId":"voc-method-v68"}] if "voc-method-v68" in ids else []),*([{"title":"方法与结论（12/7 报告版）· 主模型 VoC-S","entryId":"voc-method-20261130"}] if "voc-method-20261130" in ids else []),*([{"title":"最佳可视化：随机推理的三条规律（11-29）","entryId":"voc-best-viz-20261129"}] if "voc-best-viz-20261129" in ids else []),*([{"title":"三条 scaling law：第一版拟合（11-29）","entryId":"voc-report-laws-20261129"}] if "voc-report-laws-20261129" in ids else []),*([{"title":"下午进展：两个方向与三条 scaling law","entryId":"voc-report-afternoon-20261128"}] if "voc-report-afternoon-20261128" in ids else []),*([{"title":"一夜成果（11-27 晚 → 11-28 中午）","entryId":"voc-report-night-20261128"}] if "voc-report-night-20261128" in ids else []),*([{"title":"VoC 方法全景：架构、训练与 scaling law","entryId":"voc-method-architecture"}] if "voc-method-architecture" in ids else []),*([{"title":"VoC 排行榜（同硬件、开发面板，含种子复现）","entryId":"voc-report-p51-leaderboard-20261124"}] if "voc-report-p51-leaderboard-20261124" in ids else []),*([{"title":"2026-11-23 下午总结：有界级联与实验矩阵","entryId":"voc-report-p50-afternoon-20261123"}] if "voc-report-p50-afternoon-20261123" in ids else []),*([{"title":"数值选项换序实验","entryId":"voc-replay-option-order"}] if "voc-replay-option-order" in ids else []),*([{"title":"STOP 后的三个终答位置","entryId":"voc-replay-stop-release"}] if "voc-replay-stop-release" in ids else []),
                      *([{"title":"175 题冻结迁移 · 数值校正回放","entryId":"voc-replay-calibrated"}] if "voc-replay-calibrated" in ids else []),
                      *([{"title":"短算式、原生终答与配对账单","entryId":"voc-replay-expression"}] if "voc-replay-expression" in ids else []),
                      *([{"title":"逐题播放 351 题续写预算","entryId":"voc-replay-mixed-budget"}] if "voc-replay-mixed-budget" in ids else []),
                      *([{"title":"回放 32 题预算与实测终答","entryId":"voc-replay-abstention-budget"}] if "voc-replay-abstention-budget" in ids else []),
                      *([{"title":"逐题播放自然终答与成本","entryId":"voc-replay-native-answer"}] if "voc-replay-native-answer" in ids else []),
                      *([{"title":"播放 477 题实测批次","entryId":"voc-replay-mmlupro-477"}] if "voc-replay-mmlupro-477" in ids else []),
                      {"title":"私有图片审核 · Figure 1 新版","sourceUrl":FIGURE_SITE+"#figure-01"},
                      {"title":"私有图片审核 · Figure 2 新版","sourceUrl":FIGURE_SITE+"#figure-02"},
                      {"title":"私有图片审核 · 全部图片","sourceUrl":FIGURE_SITE},
                      *[{"title":x.get("title"),"sourceUrl":url(x.get("sourceUrl"))} for x in nav.get("entries",[])]],
    }
    development=next((item for item in items if item["id"]==current.get("latestDevelopmentId")),None)
    if development:
        home["latestInternalResult"]={
            "itemId":development["id"],"title":development["title"],"summary":development["summary"],
            "updatedAt":development["updatedAt"],"sourceUrl":development["sourceUrl"],
        }
    return home


def refresh_station(directory, data):
    pointer_path=directory/"voc.json"
    pointer=load(pointer_path,{})
    root=Path(pointer.get("contentRoot",""))
    # Since 2026-11-23 refresh_catalog.py points voc.json at a published snapshot
    # (<station>/research-site-handoff/snapshots/voc-*) and owns that pointer; accept it and leave it alone.
    snapshot=root.parent.name=="snapshots" and root.name.startswith("voc-") and root.parent.parent.resolve()==directory.resolve()
    if pointer.get("projectId")!="voc" or not (root.resolve()==ROOT or snapshot):
        raise ValueError("The station handoff directory lacks the existing VoC pointer.")
    if not snapshot:
        pointer.update(offlineEntries=data["totals"]["offlineItems"],
                       referencedAssetCount=data["totals"]["distinctOfflineFiles"])
        save(pointer_path,pointer)
    home=data["home"]
    progress=home["progress"]
    status=directory/"project-status"/"voc.json"
    status.parent.mkdir(mode=0o700,exist_ok=True)
    updated=progress["updatedAt"]
    old=load(status,{})
    existing=timestamp(old.get("lastVerifiedAt"))
    if existing and datetime.fromisoformat(existing)>datetime.fromisoformat(updated):
        return
    tasks=[{**t,"statusCode":t["status"],"status":TASK_LABELS.get(t["status"],t["status"])}
           for t in home["tasks"]]
    save(status,{"projectId":"voc","stage":progress["stage"],"lastVerifiedAt":updated,
                 "work":progress["currentWork"],"next":progress["next"],"blockers":progress["blockers"],
                 "sourceUrl":progress["sourceUrl"],"tasks":tasks})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extracted",type=Path)
    p.add_argument("--manuscript",type=Path)
    p.add_argument("--handoff",type=Path)
    p.add_argument("--station-handoff",type=Path)
    args=p.parse_args()
    os.umask(0o077)
    items=[]
    paper_versions=documents(items)
    recent=experiments(items)
    reports(items,args.extracted,args.handoff)
    figures(items,args.manuscript,args.handoff)
    local_results(items)
    if replay:=local_file("assets/replays/mmlupro-477/index.html"):
        items.append(entry("voc-replay-mmlupro-477","477 题 · 实测批次回放","figure",
            summary="播放或拖动真实批次，同步查看题面、采用的答案、准确率、生成与完整 token、实测耗时。",
            resultSummary="两个种子和 120 个实测批次。按真实批次显示阶梯读数，耗时来自两条策略各自的运行窗口。",
            localPath=replay,updatedAt=modified(ROOT/replay),status="development",
            dateBasis="本机回放生成时间",sourceUrl=CONFIRMATION_PAGE,
            versions=[{"version":"本机可播放回放","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay:=local_file("assets/replays/native-answer/index.html"):
        frozen=RUNS/"short-option-rotation-development"/"mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/PURCHASE_FROZEN.json"
        release="native-answer-"+digest(frozen)[:12]
        items.append(entry("voc-replay-native-answer","47 道训练题 · 自然终答截断回放","figure",
            summary="按题和种子同步查看真实终答原文、四个截断点、正确性、生成与总 token。",
            resultSummary=f"{release} · 6 道预选题在最长终答下两个种子都获救，6 道匹配对照中有 5 道保持两次正确。训练诊断。",
            localPath=replay,updatedAt=modified(ROOT/replay),status="development",dateBasis="本地回放生成时间",
            versions=[{"version":release,"localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/option-order/index.html"):
        items.append(entry("voc-replay-option-order","数值选项换序实验 · 160 道作者留出题","figure",
            summary="播放两个选项顺序和逐候选核验，查看原题、模型选择、作者答案与实际输入 token。",
            resultSummary="原底模与分别训练的两个 LoRA 在相同题目上对照。每一步显示原始测量；分数为归一化的相对分数。",
            localPath=replay,updatedAt=modified(ROOT/replay),status="development",dateBasis="本机回放生成时间",
            versions=[{"version":"作者留出 160 题","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/stop-release/index.html"):
        items.append(entry("voc-replay-stop-release","STOP 后终答的三个实测位置","figure",
            summary="逐题播放终答写到 96、192、320 个 token 时的原文、选项分差、账单和完整原版。",
            resultSummary="689 个题种子状态。来源组冻结的 192-token 结论词规则在另一组为 228／219，原版为 221／223。",
            localPath=replay,updatedAt=modified(ROOT/replay),status="development",dateBasis="本地回放生成时间",
            versions=[{"version":"192-token 结论词开发规则","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/reserved-numeric/index.html"):
        items.append(entry("voc-replay-calibrated","175 题冻结迁移 · 数值校正与终答","figure",
            summary="回放 128 道预留模型分支题和 47 道程序题的新读出，展示真实数值分数、原版终答及两份账单。",
            resultSummary="正确数 113／117，对照 106／107。完整生成节省 54.58%／48.46%。历史题的新读出，未达双种子门槛。",
            localPath=replay,updatedAt=modified(ROOT/replay),status="development",dateBasis="本地回放生成时间",
            versions=[{"version":"calibrated-action-83f79d230a77","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/leaderboard-20261130/index.html"):
        items.append(entry("voc-leaderboard-20261130","排行榜 · 随机推理赛道（2026-11-30）：用更少的 token 拿更高的准确率","figure",
            summary="四个赛道（1.7B / 0.6B × 1,100 道开发题；0.6B 同一轨迹每 32 token 可检查；0.6B 每个 token 都可决策），我们的模型（标日期）对固定策略和按论文规则复现的 DeepConf / DEER / Dynasor / 隐状态阈值；同题同 token 记账，参数在另一半题上选。",
            resultSummary="1.7B：VoC-S 54.1% @ 1,480 token/题 vs 8 票多数投票 52.0% @ 6,215（+2.0 pp，少 76%）；0.6B：VoC-S 48.7% @ 2,549 vs 48.6% @ 5,633（少 55%）；同一轨迹续写 46.0% @ 903 vs DeepConf 式 45.9% @ 1,412（少 36%）；每 token 小 Q 网络（学到何时取最高/何时抽）≤400 token 时 38.5%，同 token 内最好的规则 30.3%。开发数据。",
            localPath=replay,previewPath="assets/replays/leaderboard-20261130/preview.png",updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            versions=[{"version":"leaderboard-20261130","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/method-20261130/index.html"):
        figs = ["fig_vocs.png", "fig_upper_right.png", "fig_laws_en.png", "fig_leaderboard.png", "fig_law1.png", "fig_law2.png", "fig_law3.png"]
        items.append(entry("voc-method-20261130","VoC 方法与结论（12/7 报告版）：主模型 VoC-S、直觉、训练、三条定律与可提交结论","report",
            summary="新主模型 VoC-S：冻结的推理模型 + 读答案末尾隐状态的价值探针，在每道题上决定作答 / 接着想 / 按定律②的温度重采 / 加权复核；低预算备选为 v60 有界级联（省 54%）；每个部件怎么训练；什么时候该随机、什么时候停；三个主结果、失败的尝试、12/7 能写的结论清单与 12/27 终稿计划。",
            resultSummary="开发集（嵌套选参）：VoC-S 同预算胜过最好的固定策略，1.7B 6/6 预算 +1.2~+7.8 pp（≈1k token：51.7% 对 43.9%），0.6B 5/6（−0.7~+4.4 pp）；学到的探针在 100% 的题上调用、45–99% 的题上决定继续加算力。v60 +2.7~+4.1 pp、省 54–56% token（外部 15 种 0 过线）；三条定律 18/18 设定吻合；隐状态选择器 +2.2~+7.7 pp，前沿斜率每翻倍 +3.4~3.7 → +5.1~5.2 pp。独立题与跨数据集的边界已标明。",
            localPath=replay,previewPath="assets/replays/method-20261130/preview.png",updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            assets=[{"name":f,"localPath":f"assets/replays/method-20261130/{f}"} for f in figs],
            versions=[{"version":"method-20261130","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/laws-viz-20261129/index.html"):
        items.append(entry("voc-best-viz-20261129","最佳可视化：随机推理的三条规律（交互图）","figure",
            summary="定律①一个都没答对的比例随样本数按幂律下降（14 个设定在对数坐标里都是直线）；定律②最优温度随样本预算升高；定律③准确率–token 前沿按对数增长，学习型加权停止位于前沿上。",
            resultSummary="18 个设定全部完成。① 全错比例=c·k^−α，α=0.36–0.44（0.6B）/0.29–0.34（1.7B），样本翻倍投票多 2–4 pp；② 最优温度随样本数上升：k=1 时 6 种里 5 种 T*=0.3，k=8 时全部 T*≥0.6，T=1.0 仅在 1.7B 思考 512、k≥3 略好（≤0.5 pp）；③ 最佳准确率=0.086+0.049·ln B（0.6B）/0.088+0.054·ln B（1.7B），token 翻倍多 3.4/3.7 pp；隐状态加权停止 1.7B 55.8%@2,564 token，比 8 票多数投票高 4 pp、少 38% token；18 个设定隐状态加权投票全部胜过多数投票（+2.2~+7.7 pp，最高 59.4%）。开发数据。",
            localPath=replay,previewPath="assets/replays/laws-viz-20261129/preview.png",updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            versions=[{"version":"laws-viz-20261129","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/laws-20261129/index.html"):
        items.append(entry("voc-report-laws-20261129","Compute-Optimal Stochastic Reasoning：三条 scaling law 第一版拟合","figure",
            summary="定律①覆盖率与投票随样本数的幂律/对数增长；定律②最优温度随样本预算升高、随模型可靠度下降；定律③准确率–token 前沿由自适应停止占据。",
            resultSummary="1−pass@k≈c·k^−α（α=0.29–0.40，随 T 升高）；1.7B 的 T* 在 k≤2 为 0.3、k≥4 为 0.6；2 票一致即停用 37% token 得 8 投票约 98% 准确率；强制作答使 1.7B 单样本 17.8→43.4%。",
            localPath=replay,updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            versions=[{"version":"laws-20261129","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/afternoon-20261128/index.html"):
        items.append(entry("voc-report-afternoon-20261128","VoC 下午进展：两个方向与三条 scaling law 的状态","figure",
            summary="方向 1（高准确率下省更多 token）：v60 仍最好，最大浪费在作答阶段；方向 2（论文三条定律）：再采一个样本的价值已拟合，最优随机程度与计算最优点在采集中。",
            resultSummary="覆盖率 1−pass@k ≈ 0.70·k^−0.29（T=0.3）/ k^−0.31（T=0.6）；投票+带推理打分破平 k=8 达 44.8%；3 票一致即停用 78% token 得 98% 准确率。",
            localPath=replay,updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            versions=[{"version":"afternoon-20261128","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/night-20261128/index.html"):
        items.append(entry("voc-report-night-20261128","VoC 一夜成果：11-27 晚 → 11-28 中午","figure",
            summary="三个原始结论在逐步框架上的量化（v61/v62）、隐藏状态与 1.7B、随机多样本投票与「何时停」、本地 MLX 测试、GPU 同卡并行利用率与下一步建议。",
            resultSummary="逐步挑动作不超过固定策略（0.6B 预登记 0/4）；隐藏状态知道会不会答对（AUC 0.67/0.72）但不知道哪个动作更好；8 样本投票 +13.7 pp。",
            localPath=replay,updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            versions=[{"version":"night-20261128","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/architecture/index.html"):
        items.append(entry("voc-method-architecture","VoC 方法全景：架构、训练、策略与 scaling law 进度","figure",
            summary="完整框架图（训练 / 部署 / 选动作规则）、v60 每一步做法、控制器怎么训练、贪心还是随机、logistic 排序损失、数据集、效果，以及 scaling law 目标的达成情况和下一步建议。",
            resultSummary="效率目标在开发集达到（4090 六种子 11/12 格，+2.73 pp、省 54.6%）；独立验收进行中；随机元推理的 scaling law 尚未达到。",
            localPath=replay,updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            versions=[{"version":"方法全景","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/method-v68/index.html"):
        items.append(entry("voc-method-v68","v68 方法详解：写答案时每个 token 决定“现在收尾还是接着写”（含 v68b 四个动作、v68c、v69 算术 VERIFY）","report",
            summary="面向新读者的完整说明：背景（token、思考与答案、Original70、v60）、一个真实例子、v68 的流程、小网络看什么和怎么训练、取最高与按概率抽、v68b 的 STOP / CONTINUE / VERIFY / RESTART、公平比较的做法、全量结果、局限和术语表。",
            resultSummary="v68 保准确率档 43.2% @ 320 token（v60 43.3% @ 334，8/8 格）；省 token 档 42.9% @ 286（比 Original70 +3.6 pp、省 61%）；v68b 四动作 44.4% @ 389（比 v60 高 1.0 pp，多 16% token）。开发数据。",
            localPath=replay,previewPath="assets/replays/method-v68/preview.png",updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            versions=[{"version":"2026-12-01","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/leaderboard/index.html"):
        items.append(entry("voc-replay-leaderboard","VoC 总排行榜（2026-12-01 更新）：我们的全部方法、★ 基线和相关论文","figure",
            summary="一张总表：我们的方法（v60、v63–v68）、已复现的外部方法、对照，以及 16 篇未复现的相关论文（含思路介绍）；★ 标出 Original70（只有 4 个策略）、Knowing When to Quit、CoT2-Meta。每行都和同一批题上的 Original70 比准确率和 token；下方保留标准设置（1,100 题 × 4 种子）的散点图、格子和 token 分布。",
            resultSummary="外部无训练方法 0/8 格过门槛；我们的 v60（5090）最好 8/8。各方法只和同一张显卡上的 Original70 比较。开发数据。",
            localPath=replay,previewPath="assets/replays/leaderboard/preview.png" if (ROOT/"assets/replays/leaderboard/preview.png").is_file() else None,updatedAt=modified(ROOT/replay),status="development",dateBasis="本机生成时间",
            versions=[{"version":"排行榜数据","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/expression/index.html"):
        items.append(entry("voc-replay-expression", "351 道开发题 · 短算式与真实终答", "figure",
            summary="选择种子和分支，播放被冻结策略纠正或改错的题，与原版和三次短算式对照。",
            resultSummary="两种子正确数 223／219，原版 221／223。回放按原始批次重建，两个种子分别核对。",
            localPath=replay, updatedAt=modified(ROOT/replay), status="development",dateBasis="本地回放生成时间",
            versions=[{"version":"expression-7e52b09b5e4b","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay := local_file("assets/replays/mixed-budget/index.html"):
        items.append(entry("voc-replay-mixed-budget", "351 道 MathQA 开发题 · 原生续写预算回放", "figure",
            summary="按题和种子播放 384、416、448 三个实测位置，查看原生推理、实际选项、原版答案与费用。",
            resultSummary="固定追加 448 token 为 223／220，原版为 221／223。生成节省 49.42%／54.48%。开发回放。",
            localPath=replay, updatedAt=modified(ROOT/replay), status="development",dateBasis="本地回放生成时间",
            versions=[{"version":"351 题双种子开发回放","localPath":replay,"sha256":digest(ROOT/replay)}]))
    if replay:=local_file("assets/replays/abstention-budget/index.html"):
        prefix=RUNS/"short-option-rotation-development"/"mmlu-transfer/science-training/range-training-mixed/original-pairs/stratified/capped-tail/budget-split/common-menu/program-check/prospective-budget32"
        version="abstention-budget-"+digest(prefix/"FROZEN.json")[:12]
        items.append(entry("voc-replay-abstention-budget","32 道 MathQA 开发题 · 四种预算策略回放","figure",
            summary="逐题播放或拖动，按种子核对预算决定、四种真实终答、累计正确数、生成与含输入总量。",
            resultSummary=f"{version} · 32 题、两个种子、四种策略，256 份真实输出。每题展示所在批次的实测时长。",
            localPath=replay,updatedAt=modified(ROOT/replay),status="development",dateBasis="本地回放生成时间",
            versions=[{"version":version,"localPath":replay,"sha256":digest(ROOT/replay)}]))
    home=prepare_home(items,recent)
    ids={i["id"] for i in items}
    assert len(ids)==len(items), "Catalog identities must be unique"
    for i in items:
        if i["localPath"]:
            assert local_file(i["localPath"])
        for version in i["versions"]:
            if version.get("localPath"):
                assert local_file(version["localPath"])
    figures_open=[a for a in items if a.get("figureNumber") and a["localPath"]]
    gaps={
        "paperNumbersWithoutNotionRecord":sorted(set(range(1,76))-paper_versions),
        "paperRecordsWithoutLocalPdf":[a["id"] for a in items if a["kind"]=="paper" and not a["localPath"]],
        "reviewFiguresWithoutExactCurrentAsset":[a["figureNumber"] for a in items if a.get("figureNumber") and not a["localPath"]],
        "notionExperimentRecordsWithoutEditTime":sum(not a["updatedAt"] for a in items
                                                   if a["kind"]=="experiment" and a["sourceUrl"]),
        "reviewWebsiteOfflineRuntime":False,"publishedWebsiteVersionsLocallyExecutable":False,
        "gapNotes":["原评审站要求账号登录。线上评论、表单运行状态和未找回的评审图像在目录中保留原站入口。",
                    "项目私有 GitHub 要求原账号凭据。本机清单包含交接包的报告和审计文件。"],
    }
    totals={
        "records":len(items),"offlineItems":sum(bool(i["localPath"]) for i in items),
        "byKind":dict(Counter(i["kind"] for i in items)),
        "offlineCurrentReviewFigures":len(figures_open),
        "websiteVersions":next((len(i["versions"]) for i in items if i["id"]=="voc-review-web-history"),0),
    }
    paths = [p for i in items for p in
             ([i["localPath"]] if i["localPath"] else [])+[v["localPath"] for v in i["versions"] if v.get("localPath")]]
    totals["distinctOfflineFiles"]=len(set(paths))
    data={"schemaVersion":1,"project":PROJECT,"projectId":"voc","timeZone":str(TZ),
          "generatedAt":datetime.now(TZ).isoformat(timespec="seconds"),
          "homepage":"homepage.json","assetRoot":".","home":home,"totals":totals,"gaps":gaps,"items":items}
    save(ROOT/"manifest.json",data)
    save(ROOT/"homepage.json",home)
    save(ROOT/"gaps.json",gaps)
    template=(ROOT/"index.template.html")
    if template.is_file():
        payload=json.dumps(data,ensure_ascii=False).replace("<",r"\u003c")
        (ROOT/"index.html").write_text(template.read_text(encoding="utf-8").replace("__VOC_CATALOG__",payload),encoding="utf-8")
    if args.station_handoff:
        refresh_station(args.station_handoff,data)
    print(json.dumps({"totals":totals,"gaps":gaps},ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()

