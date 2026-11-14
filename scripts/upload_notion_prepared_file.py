"""Send one local file to the exact short-lived URL issued by Notion's tool.

No persistent API token is used. Configuration/response belong in ignored outputs/.
"""
import argparse
import json
from pathlib import Path
import secrets
from urllib.parse import urlparse
from urllib.request import Request, urlopen

def main():
    p=argparse.ArgumentParser()
    p.add_argument("config"); p.add_argument("file"); p.add_argument("response")
    a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text())
    url=cfg["upload_url"]
    parsed=urlparse(url)
    if parsed.scheme!="https" or parsed.hostname!="api.notion.com" or not parsed.path.startswith("/v1/mcp/file_uploads/"):
        raise ValueError("Unexpected upload destination")
    f=Path(a.file)
    if f.stat().st_size>20*1024**2: raise ValueError("Single-part upload exceeds 20 MiB")
    boundary="voc-"+secrets.token_hex(16)
    filename=cfg["filename"]
    if any(c in filename for c in '\r\n"'): raise ValueError("Invalid filename")
    head=(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
          f'Content-Type: {cfg.get("content_type","application/octet-stream")}\r\n\r\n').encode()
    body=head+f.read_bytes()+f"\r\n--{boundary}--\r\n".encode()
    headers=dict(cfg["upload_headers"])
    headers["Content-Type"]=f"multipart/form-data; boundary={boundary}"
    # Exactly one POST; do not retry an ambiguous response.
    with urlopen(Request(url,data=body,headers=headers,method="POST"),timeout=60) as r:
        result=json.load(r)
    Path(a.response).write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:result[k] for k in ("file_upload_id","markdown_source","suggested_markdown","status") if k in result}))
    Path(a.config).unlink()

if __name__=="__main__": main()
