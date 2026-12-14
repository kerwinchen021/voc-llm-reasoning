from playwright.sync_api import sync_playwright
LB='/mnt/user-data/uploads/LLM Generative AI/research-site-handoff/voc/assets/replays/leaderboard/index.html'
LV='/mnt/user-data/outputs/laws-viz.html'; O='/mnt/user-data/outputs/method/'
with sync_playwright() as p:
    b=p.chromium.launch(executable_path='/usr/bin/google-chrome')
    pg=b.new_page(viewport={'width':1280,'height':1000},device_scale_factor=2); pg.goto('file://'+LB); pg.wait_for_timeout(1500)
    card=pg.locator('#scatter').locator('xpath=ancestor::div[contains(@class,"card")][1]'); card.screenshot(path=O+'fig_leaderboard.png')
    pg.close()
    pg=b.new_page(viewport={'width':1280,'height':1000},device_scale_factor=2); pg.goto('file://'+LV); pg.wait_for_timeout(1500)
    for i,sel in enumerate(['#c1','#c2','#c3']):
        pg.locator(sel).locator('xpath=ancestor::div[contains(@class,"card")][1]').screenshot(path=O+f'fig_law{i+1}.png')
    b.close()
