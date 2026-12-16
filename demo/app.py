"""将已有回放与本地前端资源打包为单个离线 HTML。"""

import argparse
import json
import sys
import webbrowser
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stdn_demo.replay import load_replay, replay_path

HERE = Path(__file__).resolve().parent


def build_page(path):
    replay = load_replay(path)
    page = (HERE / "index.template.html").read_text(encoding="utf-8")
    payload = json.dumps(replay, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assets = {
        "__STYLES__": (HERE / "static/style.css").read_text(encoding="utf-8"),
        "__SCRIPT__": (HERE / "static/replay.js").read_text(encoding="utf-8"),
        "__REPLAY_DATA__": payload.replace("<", "\\u003c"),
    }
    for marker, content in assets.items():
        if page.count(marker) != 1:
            raise ValueError(f"模板占位符缺失或重复 {marker}")
        page = page.replace(marker, content)
    destination = path.with_name("index.html")
    temporary = destination.with_suffix(".html.tmp")
    temporary.write_text(page, encoding="utf-8")
    temporary.replace(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="默认选择最近完成的回放")
    parser.add_argument("--open", action="store_true", help="生成后用默认浏览器打开")
    args = parser.parse_args()
    try:
        destination = build_page(replay_path(args.run))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(destination)
    if args.open:
        webbrowser.open(destination.as_uri())


if __name__ == "__main__":
    main()
