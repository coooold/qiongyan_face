"""Run the body demo and original head page in Chromium against a running static server."""
from argparse import ArgumentParser
from io import BytesIO
import json
import math
from pathlib import Path
from urllib.parse import urljoin

from PIL import Image, ImageChops
from playwright.sync_api import expect, sync_playwright


def canvas_pixels(page):
    canvas = page.locator("#viewport canvas")
    canvas.evaluate("(node) => node.scrollIntoView({block:'center'})")
    screenshot = page.screenshot(clip=canvas.bounding_box(), animations="disabled")
    return Image.open(BytesIO(screenshot)).convert("RGB")


def assert_changed(previous, current, label):
    difference = ImageChops.difference(previous, current).getbbox()
    assert difference, f"{label} did not change the rendered canvas"


def test_live(browser, base, output):
    page = browser.new_page(viewport={"width": 1320, "height": 990}, accept_downloads=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(urljoin(base, "body.html"), wait_until="domcontentloaded")
    expect(page.locator("#live")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#compare")).to_be_enabled(timeout=45000)
    reference = page.get_by_role("link", name="查看骨架基准图")
    assert page.request.get(urljoin(page.url, reference.get_attribute("href"))).ok
    page.locator('[name="width"]').fill(".29")
    page.locator("#reference-reset").click()
    expect(page.locator('[name="width"]')).to_have_value("0.33")
    expect(page.locator('[name="stagger"]')).to_have_value("0.23")
    page.locator("#front").click()
    expect(page.locator("#front")).to_have_attribute("aria-pressed", "true")
    front = canvas_pixels(page)
    page.locator("#side").click()
    expect(page.locator("#side")).to_have_attribute("aria-pressed", "true")
    side = canvas_pixels(page)
    assert_changed(front, side, "Orthographic camera")
    if output:
        front.save(output / "reference-front.png")
        side.save(output / "reference-side.png")
    page.locator("#full").click()
    canvas = page.locator("#viewport canvas")
    bounds = canvas.bounding_box()
    x, y = bounds["width"] * .5, bounds["height"] * .41
    canvas.click(position={"x": 12, "y": 12})
    expect(page.locator("#summary")).to_contain_text("实时平衡中")
    canvas.click(position={"x": x, "y": y})
    expect(page.locator("#summary")).to_have_text("已施加第 1 次推力。")
    expect(page.locator("#stage-status")).to_contain_text("推力 1 次", timeout=15000)
    page.mouse.move(bounds["x"] + x, bounds["y"] + y)
    page.mouse.down()
    page.mouse.move(bounds["x"] + x + 44, bounds["y"] + y + 16, steps=5)
    page.mouse.up()
    expect(page.locator("#summary")).to_have_text("已施加第 1 次推力。")
    with page.expect_download() as download:
        page.locator("#export").click()
    report = json.loads(Path(download.value.path()).read_text())
    assert report["mode"] == "live"
    result = report["live"]
    assert result["tapCount"] == 1
    assert result["impacts"][0]["body"] == "torso"
    assert result["impacts"][0]["seconds"] == .12
    short_force = math.hypot(*result["impacts"][0]["force"])
    assert any(frame["wrench"] for frame in result["frames"])
    assert any(frame["control"]["footGain"] == 0 for frame in result["frames"])
    assert result["result"] == "running"
    if output:
        page.locator("#full").click()
        page.screenshot(path=output / "body-live.png", full_page=True)
        download.value.save_as(output / "body-live.json")
    canvas.focus()
    canvas.press("Space")
    expect(page.locator("#summary")).to_have_text("已施加第 2 次推力。")
    page.locator("#reset").click()
    canvas.scroll_into_view_if_needed()
    bounds = canvas.bounding_box()
    page.mouse.move(bounds["x"] + bounds["width"]*.5, bounds["y"] + bounds["height"]*.41)
    page.mouse.down()
    expect(page.locator("#charge")).to_be_visible()
    expect(page.locator("#force-value")).to_have_text("800 N", timeout=15000)
    assert short_force < 800
    if output:
        page.locator("#viewport").screenshot(path=output / "body-charged.png")
    page.mouse.up()
    expect(page.locator("#charge")).to_be_hidden()
    expect(page.locator("#summary")).to_have_text("已施加第 1 次推力。")
    expect(page.locator("#stage-status")).to_have_attribute("data-phase", "getup", timeout=30000)
    expect(page.locator("#recovery-count")).to_contain_text("1 次起身", timeout=45000)
    expect(page.locator("#stage-status")).to_have_attribute("data-phase", "balance")
    with page.expect_download() as download:
        page.locator("#export").click()
    recovered = json.loads(Path(download.value.path()).read_text())["live"]
    assert recovered["tapCount"] == 1
    assert math.isclose(math.hypot(*recovered["impacts"][0]["force"]), 800)
    assert recovered["recovery"]["getups"] >= 1 and recovered["result"] == "running"
    if output:
        download.value.save_as(output / "body-recovered.json")
    assert not errors, errors
    page.close()


def test_body(browser, base, output):
    page = browser.new_page(viewport={"width": 1440, "height": 980}, accept_downloads=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(urljoin(base, "body.html"), wait_until="domcontentloaded")
    expect(page.locator("#compare")).to_be_enabled(timeout=45000)
    expect(page.locator("#contacts")).to_have_text("4 / 4")
    if output:
        page.screenshot(path=output / "body-overview.png", full_page=True)

    page.locator("summary").click()
    page.locator("#close-up").click()
    neutral = canvas_pixels(page)
    page.locator("#yaw").fill("30")
    expect(page.locator('[data-value="yaw"]')).to_have_text("30°")
    turned = canvas_pixels(page)
    assert_changed(neutral, turned, "Head turn")
    page.locator("#smile").fill("100")
    smiled = canvas_pixels(page)
    assert_changed(turned, smiled, "Smile")
    if output:
        page.screenshot(path=output / "body-portrait.png")
    # Freeze the animation clock so the 60 ms closed-lid interval is reproducible.
    page.clock.install()
    timestamp = page.evaluate("() => new Date(Date.now() + 1000).toISOString()")
    page.clock.pause_at(timestamp)
    page.evaluate("document.querySelector('#blink').click()")
    page.clock.run_for(135)
    closed = canvas_pixels(page)
    assert_changed(smiled, closed, "Blink")
    if output:
        closed.save(output / "body-blink.png")
    page.close()
    page = browser.new_page(viewport={"width": 1200, "height": 900}, accept_downloads=True)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(urljoin(base, "body.html"), wait_until="domcontentloaded")
    expect(page.locator("#compare")).to_be_enabled(timeout=45000)

    page.locator('button[data-preset="compact"]').click()
    page.locator('[name="ground"]').select_option("step")
    page.locator('[name="turn"]').fill("24")
    page.locator('[name="crouch"]').fill(".11")
    expect(page.locator("#contacts")).to_have_text("4 / 4")
    page.locator("#compare").click()
    expect(page.locator("#on")).to_have_attribute("data-result", "standing", timeout=45000)
    expect(page.locator("#off")).to_have_attribute("data-result", "fallen")
    expect(page.locator("#on td").nth(1)).to_have_text("5.00 s")
    page.locator("#balance").uncheck()
    expect(page.locator("#off")).to_have_attribute("data-active", "true")
    view_off = canvas_pixels(page)
    page.locator("#balance").check()
    assert_changed(view_off, canvas_pixels(page), "Balance comparison switch")
    with page.expect_download() as download:
        page.locator("#export").click()
    result = json.loads(Path(download.value.path()).read_text())
    assert result["enabled"]["initial"] == result["disabled"]["initial"]
    assert result["enabled"]["result"] == "standing" and result["disabled"]["result"] == "fallen"
    assert result["enabled"]["settings"]["turn"] == 24
    assert result["enabled"]["settings"]["crouch"] == .11
    assert result["enabled"]["settings"]["height"] == 1.58
    if output:
        download.value.save_as(output / "body-step-comparison.json")
        page.screenshot(path=output / "body-step-results.png", full_page=True)

    page.locator('[name="step"]').fill(".30")
    page.locator('[name="stagger"]').fill(".40")
    page.locator('[name="crouch"]').fill(".30")
    expect(page.locator("#notice")).to_contain_text("需要移脚")
    expect(page.locator("#compare")).to_be_disabled()
    assert not errors, errors
    page.close()


def test_original(browser, base):
    page = browser.new_page(viewport={"width": 1050, "height": 760})
    page.goto(urljoin(base, "index.html"), wait_until="domcontentloaded")
    expect(page.locator("#model-status")).to_have_text("参考头雕已载入", timeout=45000)
    # The original page still opens its reference expression controls.
    page.locator('#tab-motion').click()
    page.locator('#pose-smileClosed').fill("50")
    expect(page.locator("#model-status")).to_contain_text("表情")
    page.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3000/")
    parser.add_argument("--browser", default="/usr/bin/chromium")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--canvas", action="store_true")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        flags = ["--disable-webgl"] if args.canvas else [
            "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
        ]
        with playwright.chromium.launch(executable_path=args.browser, args=flags) as browser:
            test_live(browser, args.url, args.out)
            test_body(browser, args.url, args.out)
            test_original(browser, args.url)
    print("Chromium: body demo, exported comparison and original head page passed")


if __name__ == "__main__":
    main()
