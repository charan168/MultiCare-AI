import logging
from threading import Lock
from time import perf_counter

from flask import Flask, g, request
from werkzeug.exceptions import HTTPException

from service import SLUGS, bundle, classify

app = Flask(__name__, static_folder="web")
app.config["MAX_CONTENT_LENGTH"] = 16384
app.json.sort_keys = False
app.logger.setLevel(logging.INFO)
lock = Lock()
stats = dict(requests=0, errors=0, total_ms=0.0)


@app.before_request
def start():
    g.start = perf_counter()


@app.after_request
def record(response):
    response.headers["Cache-Control"] = "no-store"
    if request.endpoint == "predict":
        ms = round((perf_counter() - g.start) * 1000, 2)
        with lock:
            stats["requests"] += 1
            stats["errors"] += int(response.status_code >= 400)
            stats["total_ms"] += ms
        app.logger.info("prediction status=%d duration_ms=%.2f", response.status_code, ms)
    return response


@app.errorhandler(HTTPException)
def error(exc):
    return {"error": exc.name}, exc.code


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/health")
def health():
    return {"status": "ok", "models": list(SLUGS)}


@app.get("/metrics")
def metrics():
    with lock:
        return dict(stats)


@app.get("/api/v1/<slug>")
def schema(slug):
    if slug not in SLUGS:
        return {"error": "Unknown model"}, 404
    return bundle(slug)[1]


@app.post("/api/v1/<slug>/predict")
def predict(slug):
    if slug not in SLUGS:
        return {"error": "Unknown model"}, 404
    try:
        return classify(slug, request.get_json())
    except ValueError as exc:
        return {"error": str(exc)}, 422
