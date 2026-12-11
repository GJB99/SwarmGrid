"""End-to-end UI checks, using only a temporary database and a loopback server."""

import argparse
import json
import logging
from pathlib import Path
import tempfile
import threading

from playwright.sync_api import sync_playwright, expect
from werkzeug.serving import make_server
from swarmgrid.pipeline import seed
from swarmgrid.store import Store, DEMO
from swarmgrid.web import create_app


def run(page, output, test_import):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda e: print(e.text) if e.type == "error" else None)
    page.set_default_timeout(9000)
    page.goto("/", wait_until="domcontentloaded")
    expect(page.locator(".entry")).to_have_count(5)
    page.wait_for_function("""() => document.querySelector('video.master:not([hidden])').readyState>=2
        && document.querySelector('canvas').width>500
        && Array.from(document.querySelectorAll('.thumb video,.preview video')).every(v=>v.readyState>=2)""")
    page.wait_for_timeout(350)
    page.screenshot(path=output / "workspace.png", full_page=True)
    assert page.locator("#now").inner_text() != "0:00.0"
    start = page.locator("#scrub").input_value()
    page.locator("#play").click()
    page.wait_for_function(
        "t => document.querySelector('.master:not([hidden])').currentTime > t+.25",
        arg=float(start),
    )
    page.locator("#play").click()
    before = page.locator("#scrub").input_value()
    page.locator(".angle").nth(1).click()
    expect(page.locator(".angle").nth(1)).to_have_attribute("aria-pressed", "true")
    assert abs(float(before) - float(page.locator("#scrub").input_value())) < 0.15
    page.locator("#back").click()
    page.locator("#forward").click()
    page.locator("#peak").click()
    page.locator("input[data-layer=truth]").check()
    page.locator("#evidence").click()
    expect(page.locator("dialog")).to_contain_text("YOLO26n")
    page.keyboard.press("Escape")
    page.locator("#next").click()
    page.locator(".entry", has_text="Aisle junction").click()
    expect(page.locator(".angle")).to_have_count(4)
    page.locator(".entry").first.click()
    page.locator(".decision-choice").first.click()
    page.locator("textarea").fill("Needs a second look")
    page.locator(".save").click()
    expect(page.locator(".entry")).to_have_count(4)
    page.reload(wait_until="domcontentloaded")
    expect(page.locator(".entry")).to_have_count(4)
    page.locator("[data-filter=done]").click()
    expect(page.locator("textarea")).to_have_value("Needs a second look")
    page.locator("#history").click()
    expect(page.locator(".history")).to_have_count(1)
    page.keyboard.press("Escape")
    page.locator("[data-tab=insights]").click()
    expect(page.locator(".stats b").nth(2)).to_have_text("1")
    page.screenshot(path=output / "insights.png", full_page=True)
    with page.expect_download() as download:
        page.locator("[href*='export.csv']").click()
    assert "Needs a second look" in Path(download.value.path()).read_text(
        encoding="utf-8"
    )
    page.locator("[data-tab=recordings]").click()
    expect(page.locator(".record-card")).to_have_count(5)
    page.wait_for_timeout(300)
    page.screenshot(path=output / "recordings.png", full_page=True)
    page.locator(".record-card", has_text="East crossing").click()
    page.locator("[data-review]").first.click()
    page.locator(".reopen").click()
    expect(page.locator(".entry")).to_have_count(5)
    for width in (1180, 930, 768, 390, 320):
        page.set_viewport_size({"width": width, "height": 840})
        page.wait_for_timeout(200)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
        if width in (1180, 390):
            page.screenshot(path=output / f"workspace-{width}.png", full_page=True)
    print(
        "Playback, sync, reviews, persistence, history, export, navigation and responsive layouts OK"
    )
    if test_import:
        page.set_viewport_size({"width": 1320, "height": 900})
        page.locator("#import").click()
        for name, value in [("site", "Field trial"), ("zone", "Zone 42")]:
            page.locator(f"input[name={name}]").fill(value)
        demo = json.loads((DEMO / "samples.json").read_text())[0]
        page.locator("#files").set_input_files(
            [DEMO / view["file"] for view in demo["cameras"].values()]
        )
        for i, view in enumerate(demo["cameras"].values()):
            el = page.locator(".draw svg").nth(i)
            page.locator(".zone-edit input").nth(i).fill(list(demo["cameras"])[i])
            page.wait_for_function(
                "() => Array.from(document.querySelectorAll('dialog video')).every(v=>v.readyState>=2)"
            )
            for x, y in view["zone"]:
                box = el.bounding_box()
                el.click(position={"x": x * box["width"], "y": y * box["height"]})
        page.locator("#upload .save").click()
        page.wait_for_function(
            "() => document.querySelector('#source').value==='replay' || document.querySelector('#modal h2')?.textContent==='Import unavailable'",
            timeout=180000,
        )
        expect(page.locator("#source")).to_have_value("replay")
        expect(page.locator("h1")).to_have_text("Zone 42")
        expect(page.locator(".angle")).to_have_count(2)
        expect(page.locator(".entry")).to_have_count(1)
        page.locator("[data-tab=insights]").click()
        page.locator("#mark").click()
        page.locator("[name=description]").fill("New markings")
        page.locator("dialog .bright").click()
        expect(page.locator(".change")).to_contain_text("New markings")
        print(
            "Detector, file upload, drawn zones, review creation and change comparison OK"
        )
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="msedge")
    parser.add_argument("--import-video", action="store_true")
    parser.add_argument("--out", type=Path, default=Path(".swarmgrid/check"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as p:
        db = Store(temp)
        seed(db)
        server = make_server("127.0.0.1", 0, create_app(db), threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        browser = p.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(
            base_url=f"http://127.0.0.1:{server.server_port}",
            viewport={"width": 1440, "height": 900},
        )
        try:
            run(page, args.out, args.import_video)
        except Exception:
            page.screenshot(path=args.out / "failure.png", full_page=True)
            print(page.locator("body").inner_text()[-1100:].encode("ascii", "replace"))
            raise
        finally:
            browser.close()
            server.shutdown()
            server.server_close()
