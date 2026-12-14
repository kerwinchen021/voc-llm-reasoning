"""Build the fresh independent-validation sets (pre-registered; no model is run here).

Sources (free-response numeric, converted to 4-option numeric multiple choice with free2mc v3, frozen):
  tabmwp-free-test : TabMWP test split, ques_type == free_text, numeric answers (pinned PromptPG release)
  tabmwp-free-dev  : TabMWP dev split, same filter
  (ASDiv and SVAMP were dropped 2026-11-26 by the user: used in earlier project rounds whose item lists are not on
   this machine, so their freshness cannot be certified. svamp()/asdiv() are kept but unused.)
Exposure screen: word-trigram Jaccard >= 0.85 (project signature: numbers -> '#') against every previously used
prompt exported from the VoC runtime, plus all known ids, plus items already selected in this build; and, more
conservatively, trigram CONTAINMENT >= 0.85 (share of the candidate's trigrams found in one text) against every
question/problem/prompt string found anywhere in the runtime's research/artifacts/outputs files (extra_texts.jsonl),
which catches items embedded inside longer few-shot or batched prompts (e.g. earlier ASDiv/AllArith work).
Selection: qualified items ordered by sha256("fresh-validation-v1/" + id); the first CAP[source] are kept.
"""
import hashlib, io, json, re, sys, unicodedata, zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"independent-power"/"free2mc"))
import free2mc
SRC = HERE/"sources"; OUT = HERE/"sets"; OUT.mkdir(exist_ok=True)
CAP = {"tabmwp-free-test": 1600, "tabmwp-free-dev": 1600}
CUTOFF = 0.85
NUMBER = re.compile(r'\d+(?:[.,]\d+)*')
def signature(text):
    words = unicodedata.normalize('NFKC', text).casefold()
    return ' '.join(re.findall(r'[a-z]+|#', NUMBER.sub('#', words)))
def trigrams(text):
    t = signature(text).split(); return set(zip(t, t[1:], t[2:]))
def sha(b): return hashlib.sha256(b).hexdigest()
NUM = re.compile(r'^-?\d+(?:\.\d+)?$')
def number(s):
    s = str(s).strip().replace(",", "")
    return s if NUM.match(s) else None

def tabmwp(split):
    f = SRC/"pinned-tabmwp"/f"problems_{split}.json"; rows = json.loads(f.read_text())
    for idx, r in rows.items():
        if r.get("ques_type") != "free_text": continue
        g = number(r.get("answer", ""))
        if g is None: continue
        caption = (r.get("table_title") or "").strip(); table = (r.get("table") or "").strip()
        unit = (r.get("unit") or "").strip()
        q = "\n".join(p for p in (caption, table, r["question"].strip(), f"Answer unit: {unit}." if unit else "") if p)
        yield f"tabmwp:{split}:{idx}", q, g, {"source_grade": r.get("grade"), "source_unit": unit}

def svamp():
    f = next(SRC.rglob("SVAMP.json")); rows = json.loads(f.read_text())
    for r in rows:
        g = r["Answer"]; g = str(int(g)) if float(g).is_integer() else f"{g}"
        g = number(g)
        if g is None: continue
        body = r["Body"].strip(); q = (body + ("" if body.endswith(".") else ".") + " " + r["Question"].strip()).strip()
        yield f"svamp:{r['ID']}", q, g, {"source_type": r.get("Type")}

def asdiv():
    xml = None
    for f in SRC.rglob("*"):
        if f.suffix == ".zip":
            z = zipfile.ZipFile(f); name = next((n for n in z.namelist() if n.endswith("ASDiv.xml")), None)
            if name: xml = z.read(name)
        elif f.name == "ASDiv.xml": xml = f.read_bytes()
    root = ElementTree.fromstring(xml)
    for p in root.iter("Problem"):
        ans = (p.findtext("Answer") or "").split("(")[0].strip()
        g = number(ans)
        if g is None or ";" in (p.findtext("Answer") or ""): continue
        q = ((p.findtext("Body") or "").strip() + " " + (p.findtext("Question") or "").strip()).strip()
        yield f"asdiv:{p.get('ID')}", q, g, {"source_type": p.findtext("Solution-Type"), "source_grade": p.get("Grade")}

def main():
    previous = json.loads((SRC/"previous_prompt_trigrams.json").read_text())
    known = set(json.loads((SRC/"known_ids.json").read_text()))
    index = defaultdict(list); size = {}
    def add(key, grams):
        size[key] = len(grams)
        for g in grams: index[g].append(key)
    for k, v in previous.items(): add(k, {tuple(x) for x in v})
    extra = defaultdict(list); n_extra = 0
    for i, line in enumerate((SRC/"extra_texts.jsonl").open()):
        row = json.loads(line)
        if row["file"].startswith("outputs/pinned-"): continue  # raw source datasets are not exposures
        t = trigrams(row["text"]); n_extra += 1
        for g in t: extra[g].append(i)
    def contained(grams):
        if not grams: return 1.0
        cnt = defaultdict(int)
        for g in grams:
            for k in extra.get(g, ()): cnt[k] += 1
        return max(cnt.values(), default=0) / len(grams)
    def overlap(grams):
        if not grams: return 1.0
        cnt = defaultdict(int)
        for g in grams:
            for k in index.get(g, ()): cnt[k] += 1
        return max((c/(len(grams)+size[k]-c) for k, c in cnt.items()), default=0.0)
    report = {"cutoff": CUTOFF, "caps": CAP, "free2mc_sha256": sha((HERE.parent/"independent-power/free2mc/free2mc.py").read_bytes()),
              "builder_sha256": sha(Path(__file__).read_bytes()), "previous_prompts": len(previous), "known_ids": len(known), "extra_texts": n_extra, "sets": {}}
    for name, gen in (("tabmwp-free-test", lambda: tabmwp("test")), ("tabmwp-free-dev", lambda: tabmwp("dev"))):
        try: items = list(gen())
        except StopIteration: report["sets"][name] = "source missing"; continue
        st = {"candidates": len(items), "known_id": 0, "no_mc": 0, "exposed": 0, "contained": 0}
        order = sorted(items, key=lambda it: sha(("fresh-validation-v1/"+it[0]).encode()))
        kept = []
        for qid, q, g, meta in order:
            if qid in known: st["known_id"] += 1; continue
            mc = free2mc.to_mc(qid, q, g)
            if mc is None: st["no_mc"] += 1; continue
            grams = trigrams(q)
            if overlap(grams) >= CUTOFF: st["exposed"] += 1; continue
            if contained(grams) >= CUTOFF: st["contained"] += 1; continue
            add(qid, grams)
            kept.append(dict(id=qid, question=mc["question"], answer=mc["answer"], category="math", grader="numeric_v2",
                             options=mc["options"], source=name, **meta))
            if len(kept) >= CAP[name]: break
        st["kept"] = len(kept)
        body = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in kept).encode()
        (OUT/f"{name}.jsonl").write_bytes(body); st["sha256"] = sha(body)
        report["sets"][name] = st
    (HERE/"BUILD_REPORT.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["sets"], indent=1))
if __name__ == "__main__": main()
