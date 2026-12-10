"""Load the browser detector packages on the Python worker."""
import io
import os
import site
import zipfile

from _trex_web import http_get


_YOLO26_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
# Ultralytics publishes the same preset weights here with CORS on the redirect and asset.
_YOLO26_BROWSER_RELEASE = "https://huggingface.co/Ultralytics/YOLO26/resolve/45588070f19053475015dd860367c7780dd34b2a/"
_YOLO26_PRESETS = {"yolo26n.pt", "yolo26n-seg.pt", "yolo26n-pose.pt", "yolo26s-pose.pt"}


def install():
    bundled = "/python/python-packages.zip"
    if os.path.isfile(bundled):
        archive_source = bundled
    else:
        status, data = http_get("python-packages.zip")
        if status != 200:
            raise OSError(f"Could not load python-packages.zip (HTTP {status})")
        archive_source = io.BytesIO(data)
        del data
    with zipfile.ZipFile(archive_source) as archive:
        archive.extractall("/python/lib/python3.11")
    site.addsitedir("/python/lib/python3.11/site-packages")


def model_session():
    import requests

    class ModelDownloadAdapter(requests.adapters.BaseAdapter):
        def send(self, request, **kwargs):
            url = request.url
            name = url.removeprefix(_YOLO26_RELEASE)
            if name in _YOLO26_PRESETS:
                url = _YOLO26_BROWSER_RELEASE + name
            status, data = http_get(url)
            if status != 200 and name in _YOLO26_PRESETS:
                status, data = http_get(name)
            if not status:
                raise requests.ConnectionError(f"Browser could not fetch {url}", request=request)
            response = requests.Response()
            response.request = request
            response.url = request.url
            response.status_code = status
            response.raw = io.BytesIO(data)
            response.headers["Content-Length"] = str(len(data))
            return response

        def close(self):
            pass

    session = requests.Session()
    session.mount("https://", ModelDownloadAdapter())
    return session
