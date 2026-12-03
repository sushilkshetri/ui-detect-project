"""
Plain Playwright automation. No model, no computer vision.

    pip install playwright
    playwright install chromium
    python3 plain_playwright.py

Opens a real browser and runs four small scenarios so you can watch each one.
"""

from playwright.sync_api import sync_playwright

BASE = "https://the-internet.herokuapp.com"
USER = "tomsmith"
PASSWORD = "SuperSecretPassword!"


def banner(text):
    print(f"\n{'=' * 55}\n  {text}\n{'=' * 55}")


def test_login(page):
    banner("1. Login with correct credentials")

    page.goto(f"{BASE}/login")
    page.fill("#username", USER)
    page.fill("#password", PASSWORD)
    page.click("button[type=submit]")

    page.wait_for_url("**/secure")
    message = page.inner_text("#flash").strip()

    print(f"url:     {page.url}")
    print(f"message: {message.splitlines()[0]}")
    assert "secure" in page.url
    print("PASS")


def test_login_wrong_password(page):
    banner("2. Login with a wrong password")

    page.goto(f"{BASE}/login")
    page.fill("#username", USER)
    page.fill("#password", "wrong")
    page.click("button[type=submit]")

    page.wait_for_selector("#flash")
    message = page.inner_text("#flash").strip()

    print(f"url:     {page.url}")
    print(f"message: {message.splitlines()[0]}")
    assert "invalid" in message.lower()
    print("PASS")


def test_checkboxes(page):
    banner("3. Tick and untick checkboxes")

    page.goto(f"{BASE}/checkboxes")
    boxes = page.query_selector_all("input[type=checkbox]")
    print(f"found {len(boxes)} checkboxes")

    for i, box in enumerate(boxes, 1):
        before = box.is_checked()
        box.click()
        after = box.is_checked()
        print(f"  checkbox {i}: {before} -> {after}")
        assert before != after

    print("PASS")


def test_dropdown(page):
    banner("4. Pick an option from a dropdown")

    page.goto(f"{BASE}/dropdown")
    page.select_option("#dropdown", "2")

    selected = page.eval_on_selector(
        "#dropdown", "el => el.options[el.selectedIndex].text")

    print(f"selected: {selected}")
    assert selected == "Option 2"
    print("PASS")


def test_broken_selector(page):
    banner("5. What happens when a selector breaks")

    page.goto(f"{BASE}/login")
    page.fill("#username", USER)
    page.fill("#password", PASSWORD)

    # The markup moved, or someone renamed an id. The element is still on
    # screen and still works, but the test cannot reach it.
    broken = "#submit-button-renamed"
    try:
        page.click(broken, timeout=3000)
        print("clicked — unexpected")
    except Exception:
        print(f"{broken} not found")
        print("the button is right there on screen, but the test stops here")
        print("FAIL (this is the problem the project is about)")


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, slow_mo=500)
        page = browser.new_page(viewport={"width": 1280, "height": 800})

        test_login(page)
        test_login_wrong_password(page)
        test_checkboxes(page)
        test_dropdown(page)
        test_broken_selector(page)

        input("\npress enter to close the browser...")
        browser.close()


if __name__ == "__main__":
    main()