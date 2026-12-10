"""Serve the local TRex build with emrun and a no-store cache policy."""

import sys

sys.path.insert(0, sys.argv[1])
import emrun


class NoStoreHandler(emrun.HTTPHandler):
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
