import argparse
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
from FakeNewsDetection.Classifiers.model_store import models_exist, train_and_save_all


def main():
    parser = argparse.ArgumentParser(description="Run the Fake News Detection Flask web app.")
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retraining all 3 classifiers before starting the web app.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to Complete_DataSet_Clean.csv when training.",
    )
    parser.add_argument(
        "--train-only",
        action="store_true",
        help="Train and save the models, then exit without starting the web server.",
    )
    parser.add_argument(
        "--update-charts",
        action="store_true",
        help="Regenerate the 3 learning curve PNGs in FakeNewsDetection/static/ during training.",
    )
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "5000")))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if args.retrain or args.train_only or not models_exist():
        print("Training models from Complete_DataSet_Clean.csv ...", flush=True)
        train_and_save_all(
            dataset_csv=args.dataset,
            verbose=True,
            update_charts=args.update_charts,
        )
        if args.train_only:
            return

    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    url = f"http://{args.host}:{args.port}"

    print(f"Starting Fake News Detection Web App at {url}", flush=True)
    if not args.no_browser and os.environ.get("NO_BROWSER", "0") != "1" and not debug:
        Timer(1.2, lambda: webbrowser.open(url)).start()

    app.run(host=args.host, port=args.port, debug=debug)


if __name__ == "__main__":
    main()
