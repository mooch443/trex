"""Serve the local TRex build with emrun and a no-store cache policy."""

import html
import io
import sys
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

sys.path.insert(0, sys.argv[1])
import emrun


class NoStoreHandler(emrun.HTTPHandler):
    def send_head(self):
        parts = unquote(urlsplit(self.path).path).split("/")
        if "assets" in parts:
            index = parts.index("assets")
            root = Path(self.translate_path("/".join(parts[:index + 1])))
            path = root
            for name in parts[index + 1:]:
                if name.startswith(".") or "\\" in name or path.is_symlink():
                    self.send_error(404)
                    return None
                path = path / name
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                self.send_error(404)
                return None
            if path.is_dir() and urlsplit(self.path).path.endswith("/"):
                links = []
                for entry in sorted(path.iterdir()):
                    if entry.name.startswith(".") or entry.is_symlink():
                        continue
                    name = entry.name + ("/" if entry.is_dir() else "")
                    links.append(f'<a href="{quote(name)}">{html.escape(name)}</a>')
                data = ("<!doctype html>\n" + "<br>\n".join(links)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return io.BytesIO(data)
        return super().send_head()

    def send_header(self, keyword, value):
        if keyword.lower() == "cache-control":
            return
        if self.command in ("GET", "HEAD") and keyword.lower() == "access-control-allow-origin":
            return
        super().send_header(keyword, value)

    def end_headers(self):
        super().send_header("Cache-Control", "no-store")
        if self.command in ("GET", "HEAD"):
            super().send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()


emrun.HTTPHandler = NoStoreHandler
raise SystemExit(emrun.main(sys.argv[2:]))
