"""Render the research-station leaderboard page (standalone HTML, no external scripts) from dashboard/*.csv.
Run after build_dashboard.py. Output: research-site-handoff/voc/assets/replays/leaderboard/index.html"""
import csv, json, datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
OUT = PROJECT / 'research-site-handoff/voc/assets/replays/leaderboard/index.html'
def rows(name): return list(csv.DictReader(open(HERE / 'dashboard' / name, encoding='utf-8')))
def js(x): return json.dumps(x, ensure_ascii=False).replace('</', '<\\/')
tpl = (HERE / 'station_template.html').read_text(encoding='utf-8')
now = datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')
html = tpl.replace('__METHODS__', js(rows('methods.csv'))).replace('__CELLS__', js(rows('cells.csv'))).replace('__TOKENS__', js(rows('tokens.csv'))).replace('__UPDATED__', now).replace('__EXTRA__', js(json.load(open(HERE / 'dashboard' / 'extra_rows.json', encoding='utf-8'))))
OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(html, encoding='utf-8'); print(OUT, len(html))
