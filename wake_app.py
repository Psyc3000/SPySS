from playwright.sync_api import sync_playwright

APP_URL = "https://spyces.streamlit.app/"
SLEEP_TEXT = "Yes, get this app back up!"


def main():
    print(f"Opening Streamlit app: {APP_URL}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(
                APP_URL,
                wait_until="domcontentloaded",
                timeout=60000
            )
            page.wait_for_timeout(5000)

            button = page.get_by_role("button", name=SLEEP_TEXT)
            if button.count() > 0:
                button.first.click()
                print("Wake-up button clicked.")
                page.wait_for_timeout(15000)
            else:
                print("No wake-up button found; assuming the app is already running.")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
