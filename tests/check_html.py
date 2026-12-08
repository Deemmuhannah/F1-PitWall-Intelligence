"""Static check of frontend/index.html: balanced containers, expected tabs, and every element id app.js / race.js uses exists."""

import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
js = "\n".join((ROOT / "frontend" / f).read_text(encoding="utf-8") for f in ("app.js", "race.js"))


class P(HTMLParser):
    TAGS = {"section", "div", "main", "aside", "table", "nav", "header"}

    def __init__(self):
        super().__init__()
        self.stack, self.err, self.ids = [], [], set()

    def handle_starttag(self, t, a):
        a = dict(a)
        if a.get("id"):
            self.ids.add(a["id"])
        if t in self.TAGS:
            self.stack.append((t, a.get("id")))

    def handle_endtag(self, t):
        if t in self.TAGS:
            if not self.stack or self.stack[-1][0] != t:
                self.err.append((t, self.getpos()))
            else:
                self.stack.pop()


def check():
    p = P()
    p.feed(html)
    tabs = re.findall(r'class="tab[^"]*" id="(tab-[a-z]+)"', html)
    buttons = re.findall(r'data-tab="([a-z]+)"', html)
    used = set(re.findall(r'\$\("([A-Za-z0-9_-]+)"\)', js)) | set(re.findall(r'chart\("([A-Za-z0-9_-]+)"', js))
    dynamic = {i for i in used if i.startswith(("wx-", "wxrow-"))}   # created at runtime by app.js
    missing = sorted(used - p.ids - dynamic)
    return {"unclosed": p.stack, "mismatched": p.err, "tabs": tabs,
            "buttons_without_tab": [b for b in buttons if f"tab-{b}" not in tabs], "ids_missing_for_app_js": missing}


if __name__ == "__main__":
    r = check()
    for k, v in r.items():
        print(f"{k}: {v}")
    ok = not r["unclosed"] and not r["mismatched"] and not r["buttons_without_tab"] and not r["ids_missing_for_app_js"]
    print("HTML OK" if ok else "HTML PROBLEMS")
    sys.exit(0 if ok else 1)
