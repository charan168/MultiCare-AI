"""From repo root, run python export.py then python docs/screenshots.py with Playwright installed."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from threading import Thread
from playwright.sync_api import sync_playwright

server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory="public"))
Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1280, "height": 980}, reduced_motion="reduce")
    page.goto(f"http://127.0.0.1:{server.server_port}/")
    page.click("#run")
    page.wait_for_selector("#bins div")
    page.wait_for_function("document.getAnimations().every(a => a.playState !== 'running')")
    page.screenshot(path="docs/screenshots/forest.png", full_page=True)
    page.click("#compareTab")
    page.mouse.move(0, 0)
    page.wait_for_selector("#cards table")
    page.screenshot(path="docs/screenshots/comparison.png", full_page=True)
    for width in (390, 1280):
        page.set_viewport_size({"width": width, "height": 900})
        for target in ("DIABETE4", "CVDCRHD4"):
            page.select_option("#target", target)
            for cutoff in ("default", "balanced"):
                page.select_option("#cut", cutoff)
                assert page.locator("#cards td").count() == 8
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.click("#labTab")
    page.set_viewport_size({"width": 390, "height": 850})
    for button in page.locator("nav button").all():
        button.click()
        page.click("#run")
        page.wait_for_selector("#bins div")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    browser.close()
server.shutdown()
