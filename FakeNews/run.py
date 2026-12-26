import os
import sys
import webbrowser
from pathlib import Path
from threading import Timer

APP_ROOT = Path(__file__).resolve().parent
REPO_ROOT = APP_ROOT.parent
for p in (str(APP_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from FakeNewsDetection import app


def main():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    url = f"http://{host}:{port}"

    print(f"Starting Fake News Detection Web App at {url}")
    if os.environ.get("NO_BROWSER", "0") != "1" and not debug:
        Timer(1.2, lambda: webbrowser.open(url)).start()

    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
