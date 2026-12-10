"""Load the browser detector packages on the Python worker."""
import io
import site
import zipfile

from _trex_web import http_get


def install():
    status, data = http_get("python-packages.zip")
    if status != 200:
        raise OSError(f"Could not load python-packages.zip (HTTP {status})")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        del data
        archive.extractall("/python/lib/python3.11")
    site.addsitedir("/python/lib/python3.11/site-packages")


def model_session():
    import requests

    class ModelDownloadAdapter(requests.adapters.BaseAdapter):
        def send(self, request, **kwargs):
            url = request.url
            if url == "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt":
                # GitHub's release redirect does not permit cross-origin browser reads.
                url = "yolo26n.pt"
            status, data = http_get(url)
            if not status:
                raise requests.ConnectionError(f"Browser could not fetch {request.url}", request=request)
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
