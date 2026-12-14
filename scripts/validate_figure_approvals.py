"""Require explicit, version-specific human approval before figure insertion.

This command validates a returned review CSV; it never approves a figure or
modifies a manuscript. A changed PNG or PDF invalidates an old approval.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

CRITERIA=("clarity","informativeness","logical_flow","visual_hierarchy","scientific_rigor","aesthetics_consistency")


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(manifest_path, csv_path, repository_root, review_assets):
    manifest=json.loads(Path(manifest_path).read_text())
    with Path(csv_path).open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
    errors=[]; expected={r["id"]:r for r in manifest["figures"]}; seen=set(); approved=[]
    for row in rows:
        ident=row.get("figure_id")
        if ident not in expected or ident in seen:
            errors.append(f"Unknown or duplicate figure: {ident}");continue
        seen.add(ident);f=expected[ident];problems=[]
        for key,value in [("review_schema","1"),("image_sha256",f["sha256"]),("pdf_sha256",f["pdf_sha256"]),("version",f["version"])]:
            if row.get(key)!=value:problems.append("Mismatch: "+key)
        if row.get("perfect")!="true":problems.append("Human perfect/approval checkbox is not checked")
        scores={}
        for key in CRITERIA:
            raw=row.get(key,"")
            if not raw.isdigit() or not 0<=int(raw)<=10:problems.append("Missing/invalid score: "+key)
            else:scores[key]=int(raw)
        try:
            at=datetime.fromisoformat(row.get("approved_at","").replace("Z","+00:00"))
            if at.tzinfo is None:raise ValueError("Timezone required")
        except ValueError:problems.append("Missing/invalid approval time")
        for path,want in [(Path(review_assets)/f["image"],f["sha256"]),(Path(repository_root)/f["pdf_source"],f["pdf_sha256"])]:
            if not path.is_file() or sha(path)!=want:problems.append("Changed/missing asset: "+str(path))
        if problems:errors.append(dict(figure_id=ident,problems=problems))
        else:approved.append(dict(figure_id=ident,image_sha256=f["sha256"],pdf_sha256=f["pdf_sha256"],scores=scores,approved_at=row["approved_at"]))
    for ident in sorted(set(expected)-seen):errors.append("Missing review: "+ident)
    return dict(passed=not errors and len(approved)==len(expected),required=len(expected),approved=len(approved),
        checked_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha(manifest_path),csv_sha256=sha(csv_path),
        approvals=approved,errors=errors,manuscript_modified=False)


def validate_online(manifest_path, reviews_path, repository_root, review_assets, figures=None):
    """Accept explicit provisional or final decisions, without numerical scores.

    Use an authenticated server export, never locally generated approval data.
    Later revision requests revoke earlier approvals. A one-figure update can be
    checked independently; approval for other figures does not transfer to it.
    """
    manifest=json.loads(Path(manifest_path).read_text())
    payload=json.loads(Path(reviews_path).read_text())
    expected={f['id']:f for f in manifest['figures']}
    requested=set(figures or expected)
    errors=[];approved=[];latest={}
    for unknown in requested-set(expected):errors.append('Unknown requested figure: '+unknown)
    for row in payload.get('records',[]):
        if row.get('batch')!=manifest['batch']:continue
        ident=row.get('figure_id')
        if ident not in requested:continue
        seq=row.get('seq')
        if not isinstance(seq,int) or seq<1:
            errors.append('Invalid server sequence: '+str(ident));continue
        if ident not in latest or seq>latest[ident]['seq']:latest[ident]=row
        elif seq==latest[ident]['seq'] and row!=latest[ident]:errors.append('Conflicting server sequence: '+ident)
    for ident in sorted(requested&set(expected)):
        f=expected[ident];row=latest.get(ident,{});problems=[]
        if row.get('decision') not in ('provisional','perfect'):problems.append('No current explicit author approval')
        if not row.get('author_id') or not row.get('request_id'):problems.append('Missing author identity or server receipt')
        for key,value in [('image_hash',f['sha256']),('pdf_hash',f['pdf_sha256']),('version',f['version'])]:
            if row.get(key)!=value:problems.append('Mismatch: '+key)
        try:
            at=datetime.fromisoformat(row.get('created_at','').replace('Z','+00:00'))
            if at.tzinfo is None:raise ValueError('Timezone required')
        except ValueError:problems.append('Missing/invalid server approval time')
        for path,want in [(Path(review_assets)/f['image'],f['sha256']),(Path(repository_root)/f['pdf_source'],f['pdf_sha256'])]:
            if not path.is_file() or sha(path)!=want:problems.append('Changed/missing asset: '+str(path))
        if problems:errors.append(dict(figure_id=ident,problems=problems))
        else:approved.append(dict(figure_id=ident,decision=row['decision'],request_id=row['request_id'],
            approved_at=row['created_at'],image_sha256=f['sha256'],pdf_sha256=f['pdf_sha256']))
    return dict(passed=not errors and len(approved)==len(requested),required=len(requested),approved=len(approved),
        checked_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha(manifest_path),
        review_export_sha256=sha(reviews_path),approvals=approved,errors=errors,manuscript_modified=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("manifest","repository-root","review-assets","output"):p.add_argument("--"+key,type=Path,required=True)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--csv',type=Path);source.add_argument('--reviews-json',type=Path)
    p.add_argument('--figure',action='append',help='Check only this figure; repeat for a subset (online records only).')
    a=p.parse_args()
    if a.figure and a.csv:p.error('--figure requires --reviews-json')
    r=validate_online(a.manifest,a.reviews_json,a.repository_root,a.review_assets,a.figure) if a.reviews_json else validate(a.manifest,a.csv,a.repository_root,a.review_assets)
    a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:r[k] for k in ("passed","required","approved","manuscript_modified")}))
    raise SystemExit(0 if r["passed"] else 2)
