"""
Builds a Selenium Chrome WebDriver configured to look as close to a real
browser session as possible, WITHOUT crossing into anything that defeats
security controls -- this is "reduce obvious automation fingerprints",
not "impersonate a specific human" or "bypass authentication".

Anti-bot measures we handle "creatively" (per the assignment's phrasing),
and where we draw the line:
  - Rotate a small pool of realistic desktop User-Agent strings.
  - Disable the `navigator.webdriver` flag Selenium sets by default,
    since that single flag is the most common bot fingerprint check.
  - Randomize window size slightly (real users don't all use 1920x1080).
  - Human-like scroll pacing lives in rate_limiter.py, not here.
  - We do NOT attempt to solve CAPTCHAs, rotate proxies to evade IP bans,
    or forge cookies/sessions. If the target site challenges us with a
    CAPTCHA or login wall, the correct behavior is to back off / stop,
    not to fight harder -- see docs/TECHNICAL_APPROACH.md for the
    legal/ToS discussion.
"""
import random
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
]


def build_driver(headless: bool = True) -> webdriver.Chrome:
    options = Options()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")   # avoid /dev/shm OOM in containers
    options.add_argument("--disable-gpu")
    options.add_argument(f"--user-agent={random.choice(_USER_AGENTS)}")

    width = random.randint(1280, 1920)
    height = random.randint(800, 1080)
    options.add_argument(f"--window-size={width},{height}")

    # Standard flags to reduce the most common automation fingerprints.
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)

    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=options,
    )
    # Patch navigator.webdriver via CDP before any page script runs.
    driver.execute_cdp_cmd(
        "Page.addScriptToEvaluateOnNewDocument",
        {"source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"},
    )
    driver.set_page_load_timeout(30)
    return driver
