import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='/usr/bin/google-chrome')
    for src,dst,clip in [('/mnt/user-data/outputs/laws-viz.html','/mnt/user-data/outputs/viz-preview.png',None),
                         ('/mnt/user-data/uploads/LLM Generative AI/research-site-handoff/voc/assets/replays/leaderboard/index.html','/mnt/user-data/outputs/lb-preview.png',None)]:
        pg=b.new_page(viewport={'width':1280,'height':1000},device_scale_factor=1)
        pg.goto('file://'+src); pg.wait_for_timeout(1200)
        if 'laws' in src:
            el=pg.locator('#c3').bounding_box(); pg.screenshot(path=dst,full_page=True,clip={'x':40,'y':el['y']-150,'width':1200,'height':el['height']+230})
        else:
            pg.screenshot(path=dst)
        pg.close()
    b.close()
