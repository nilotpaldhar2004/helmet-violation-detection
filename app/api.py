import os, json, time, uuid, shutil, tempfile
import cv2, numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect, Query, Header, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from . import db, engine

db.init()
app = FastAPI(title="Helmet Violation Detection API", version="1.0",
              description="YOLO detection + ByteTrack tracking + SQLite violation log.")
app.mount("/results", StaticFiles(directory=str(engine.RESULTS)), name="results")


def get_sid(session_id: str | None = None, x_session_id: str | None = None) -> str:
    return (session_id or x_session_id or "default").strip()[:64]


def sweep_expired(minutes: int = 20):
    """Delete runs, events, and result media older than `minutes`."""
    try:
        files = db.cleanup_expired(minutes=minutes)
        for f in set(files):
            if f:
                try:
                    (engine.RESULTS / f).unlink()
                except OSError:
                    pass
    except Exception:
        pass


def decode(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid image file")
    return img


def with_urls(events):
    return [{**e, "snapshot_url": f"/results/{e['snapshot']}" if e.get("snapshot") else None} for e in events]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(engine.ROOT / "app" / "static" / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model": engine.MODEL_PATH.name, "classes": engine.get_model().names,
            "violation_class": engine.VIOLATION_CLASS, "min_hits": engine.MIN_HITS}


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Query(0.45, ge=0.05, le=0.95),
    imgsz: int = 640,
    session_id: str | None = Query(None),
    x_session_id: str | None = Header(None),
):
    sweep_expired(20)
    sid = get_sid(session_id, x_session_id)
    img = decode(await file.read())
    dets, counts, ms = await run_in_threadpool(engine.detect_image, img, conf, imgsz)
    out = f"{uuid.uuid4().hex[:10]}.jpg"
    cv2.imwrite(str(engine.RESULTS / out), engine.annotate(img, dets))
    viol = counts.get(engine.VIOLATION_CLASS, 0)
    heads = sum(counts.values())
    events = [{"class": d["class"], "confidence": d["confidence"], "frame": 0, "t_sec": 0.0, "snapshot": out}
              for d in dets if d["class"] == engine.VIOLATION_CLASS]
    run_id = db.save_run("image", file.filename, conf, 1, None, ms, heads, viol, heads - viol, out, events, session_id=sid)
    return {"run_id": run_id, "counts": counts, "riders": heads, "violations": viol, "compliant": heads - viol,
            "processing_ms": ms, "detections": dets, "image_url": f"/results/{out}"}


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float = Query(0.45, ge=0.05, le=0.95),
    imgsz: int = 640,
    session_id: str | None = Query(None),
    x_session_id: str | None = Header(None),
):
    sweep_expired(20)
    sid = get_sid(session_id, x_session_id)
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        await run_in_threadpool(shutil.copyfileobj, file.file, f)
        src = f.name
    out = f"{uuid.uuid4().hex[:10]}.mp4"
    try:
        res = await run_in_threadpool(engine.track_video, src, engine.RESULTS / out, conf, imgsz)
    finally:
        os.remove(src)
    if res["frames"] == 0:
        raise HTTPException(400, "Could not read any frames from this video")
    run_id = db.save_run("video", file.filename, conf, res["frames"], res["fps"], res["processing_ms"],
                         res["riders"], res["violations"], res["compliant"], out, res["events"], session_id=sid)
    res["events"] = with_urls(res["events"])
    return {"run_id": run_id, **res, "video_url": f"/results/{out}"}


@app.get("/api/runs")
def runs(
    limit: int = 50,
    session_id: str | None = Query(None),
    x_session_id: str | None = Header(None),
):
    sweep_expired(20)
    sid = get_sid(session_id, x_session_id)
    return db.list_runs(min(max(limit, 1), 500), session_id=sid)


@app.get("/api/events")
def events(
    run_id: int | None = None,
    limit: int = 100,
    session_id: str | None = Query(None),
    x_session_id: str | None = Header(None),
):
    sweep_expired(20)
    sid = get_sid(session_id, x_session_id)
    return with_urls(db.list_events(run_id, min(max(limit, 1), 500), session_id=sid))


@app.get("/api/stats")
def stats(
    session_id: str | None = Query(None),
    x_session_id: str | None = Header(None),
):
    sweep_expired(20)
    sid = get_sid(session_id, x_session_id)
    return db.stats(session_id=sid)


@app.delete("/api/history")
def clear_history(
    session_id: str | None = Query(None),
    x_session_id: str | None = Header(None),
):
    sid = get_sid(session_id, x_session_id)
    files = db.clear(session_id=sid)
    for f in set(files):
        if f:
            try:
                (engine.RESULTS / f).unlink()
            except OSError:
                pass
    return {"deleted_files": len(set(files))}


@app.post("/api/cleanup")
async def cleanup_beacon(request: Request, session_id: str | None = Query(None)):
    """Called via navigator.sendBeacon() when user refreshes or closes the tab."""
    sid = session_id
    if not sid:
        try:
            body = await request.json()
            sid = body.get("session_id")
        except Exception:
            pass
    if not sid:
        return {"deleted_files": 0}
    files = db.clear(session_id=sid.strip()[:64])
    for f in set(files):
        if f:
            try:
                (engine.RESULTS / f).unlink()
            except OSError:
                pass
    return {"deleted_files": len(set(files))}


@app.websocket("/ws")
async def ws_live(ws: WebSocket, session_id: str | None = Query(None)):
    """Webcam: client sends JPEG bytes (+ optional JSON {conf, imgsz, session_id}); server returns tracked boxes + violation summary."""
    await ws.accept()
    sid = get_sid(session_id)
    m = await run_in_threadpool(engine.new_tracker_model)
    conf, imgsz, frames, t0 = 0.45, 640, 0, time.perf_counter()
    vt = engine.ViolationTracker(fps=15.0)
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text"):
                cfg = json.loads(msg["text"])
                if cfg.get("session_id"):
                    sid = get_sid(cfg.get("session_id"))
                conf = min(max(float(cfg.get("conf", conf)), 0.05), 0.95)
                imgsz = int(cfg.get("imgsz", imgsz))
                imgsz = imgsz if imgsz in (320, 416, 640) else 640
                continue
            data = msg.get("bytes")
            if not data:
                continue
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            t = time.perf_counter()
            dets = await run_in_threadpool(engine.track_frame, m, img, conf, imgsz)
            ms = (time.perf_counter() - t) * 1000
            new = vt.update(frames, img, dets)
            frames += 1
            h, w = img.shape[:2]
            await ws.send_json({"ms": round(ms, 1), "w": w, "h": h, "detections": dets,
                                "summary": vt.summary(), "new_violations": len(new)})
    except WebSocketDisconnect:
        pass
    finally:
        if frames > 0:
            el, s = time.perf_counter() - t0, vt.summary()
            db.save_run("webcam", None, conf, frames, round(frames / el, 1), round(el * 1000),
                        s["riders"], s["violations"], s["compliant"], None, vt.events, session_id=sid)
