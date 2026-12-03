
from playwright.sync_api import sync_playwright
from automation.handle_locator import HandleLocator

URL = "https://opensource-demo.orangehrmlive.com/"
USER, PASSWORD = "Admin", "admin123"
NEW_USERNAME = "sushil_test"
NEW_PASSWORD = "Passw0rd!2026"
STEP_PAUSE = 1200        # pause after each step so the demo is easy to follow

log = []

# Pause and say what just happened, so each step is visible during the demo.
def step(page, message):
    print(f"   {message}")
    page.wait_for_timeout(STEP_PAUSE)


# Try the XPath. If it fails, find the element with the model and act there.
def do(page, xpath, *, text=None, kind=None, fill=None, label=""):
    action = "fill" if fill is not None else "click"
    name = label or (text or xpath)

    try:
        if fill is None:
            page.click(f"xpath={xpath}", timeout=3000)
        else:
            page.fill(f"xpath={xpath}", fill, timeout=3000)
        print(f"   xpath   {action:<5} {name}")
        log.append((name, xpath, "xpath", None))
        return "xpath"
    except Exception as e:
        reason = str(e).split("\n")[0][:70]

    print(f"\n   {'!' * 68}")
    print(f"   XPATH FAILED   {xpath}")
    print(f"   reason         {reason}")
    print(f"   falling back to the model")

    # call model handler
    handle_locator = HandleLocator()
    result = handle_locator.handle(page, xpath, text, kind, fill, label )
    log.extend(result)
    return "model"


# main function
def main():
    # print(f"model loaded on {detector.device}, "
    #       f"trained {detector.trained_epochs} epochs\n")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, slow_mo=600)
        page = browser.new_page(viewport={"width": 1280, "height": 800})

        # login
        # -------------------------------------------------------------------------------------------------------------
        print("LOGIN")
        page.goto(URL, wait_until="domcontentloaded")
        page.wait_for_selector("xpath=//input[@name='username']", timeout=20000)
        page.wait_for_timeout(1500)


        do(page, "//input[@name='username']",
           fill=USER, text="Username", label="username field")
        do(page, "//input[@name='password']",
           fill=PASSWORD, text="Password", label="password field")
        do(page, "//button[@type='submit']",
           text="Login", kind="button", label="login button")

        page.wait_for_url("**/dashboard/index", timeout=20000)
        step(page, "dashboard loaded")
        print("PASS  logged in\n")

        # go to the admin page
        # -------------------------------------------------------------------------------------------------------------
        print("ADMIN")
        do(page, "//span[text()='Admin']",
           text="Admin", kind="link", label="admin menu")

        page.wait_for_url("**/admin/viewSystemUsers", timeout=20000)
        page.wait_for_selector("xpath=//div[@class='oxd-table-body']", timeout=20000)
        step(page, "system users list open")
        print("PASS  admin page open\n")

        # delete any user left over from an earlier run
        # -------------------------------------------------------------------------------------------------------------
        print("CLEAN UP")
        do(page, "//*[@id='app']/div[1]/div[2]/div[2]/div/div[2]/div[3]/div/div[1]/div/div[1]/div/label/span",
           fill=None, text="checkbox", label="select all checkbox")
        do(page, "//*[@id='app']/div[1]/div[2]/div[2]/div/div[2]/div[2]/div/div/button",
           text="button", kind="button", label="delete button")

        do(page, "// *[ @ id = 'app'] / div[3] / div / div / div / div[3] / button[2]",
           text="button", kind="button", label="delete button")

        page.wait_for_timeout(2000)



        step(page, f"leftover user(s) removed")
        print("PASS  clean up done\n")

        # add a new user
        # -------------------------------------------------------------------------------------------------------------
        print("ADD USER")
        do(page, "//button[contains(., 'Add')]",
           text="Add", kind="button", label="add button")
        page.wait_for_selector("xpath=//h6[text()='Add User']", timeout=20000)
        step(page, "add user form open")

        # user role, the first dropdown
        page.click("xpath=(//div[@class='oxd-select-text-input'])[1]")
        page.wait_for_timeout(600)
        page.click("xpath=//div[@role='option']//span[text()='ESS']")
        step(page, "role set to ESS")

        # employee name, a typeahead that needs a real keystroke
        page.fill("xpath=//input[@placeholder='Type for hints...']", "a")
        page.wait_for_timeout(2500)
        page.keyboard.press("ArrowDown")
        page.keyboard.press("Enter")
        step(page, "employee picked")

        # status, the second dropdown
        page.click("xpath=(//div[@class='oxd-select-text-input'])[2]")
        page.wait_for_timeout(600)
        page.click("xpath=//div[@role='option']//span[text()='Enabled']")
        step(page, "status set to Enabled")

        do(page,"(//div[@class='oxd-form-row'])[2]//input[@class='oxd-input oxd-input--active']",
           fill=NEW_USERNAME, text="Username", label="new username")


        passwords = page.query_selector_all("xpath=//input[@type='password']")
        passwords[0].fill(NEW_PASSWORD)
        passwords[1].fill(NEW_PASSWORD)
        step(page, "password and confirmation filled")

        do(page, "//button[@type='submit']",
           text="Save", kind="button", label="save button")

        page.wait_for_url("**/admin/viewSystemUsers", timeout=20000)
        step(page, "back on the system users list")
        print(f"PASS  user {NEW_USERNAME} created\n")

        # summary
        # -------------------------------------------------------------------------------------------------------------
        by_xpath = sum(1 for *_, how, _ in log if how == "xpath")
        print("=" * 72)
        print(f"{len(log)} interactions: {by_xpath} by xpath, "
              f"{len(log) - by_xpath} by model")
        print("=" * 72)
        for name, xpath, how, match in log:
            print(f"  {how:<7} {name:<18} {xpath}")
            if match:
                print(f"{'':26} -> {match}")
        # if SHOTS.exists() and any(SHOTS.iterdir()):
        #     print(f"\nscreenshots in {SHOTS}")

        input("\npress enter to close...")
        browser.close()


if __name__ == "__main__":
    main()