"""Take a screenshot of the running demo for the README: open it, click an example photo, wait for the answer.

    uv run python app.py                  # in one terminal
    uv run python screenshot_demo.py      # in another; saves outputs/gradio_demo.png

Playwright drives the Chrome already installed on this computer, without a window and with a
fresh, empty profile (no cookies or logins from your own browser).
"""

import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

LAB = Path(__file__).resolve().parent
URL = f"http://127.0.0.1:{os.environ.get('PORT', '7860')}"
# which example to click: 0 is the first photo under the upload box
EXAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 0

with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": 1280, "height": 820})
    page.goto(URL)
    # the example photos are buttons under the upload box; click one
    page.locator("button.gallery-item").nth(EXAMPLE).click()
    # the click only puts the photo in the upload box; Submit sends it to the model
    page.get_by_role("button", name="Submit").click()
    # the answer has arrived when the label box shows chances in percent
    page.wait_for_function(
        "document.querySelector(\"[data-testid='label']\")?.innerText.includes('%')", timeout=60_000
    )
    # let the bars finish their small animation
    page.wait_for_timeout(1500)
    page.screenshot(path=str(LAB / "outputs" / "gradio_demo.png"), full_page=True)
    browser.close()
print("saved outputs/gradio_demo.png")
