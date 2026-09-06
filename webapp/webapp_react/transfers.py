from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException
from fastapi.responses import JSONResponse

MAX_MODEL_UPLOAD = 128 * 1024 ** 2
MAX_WORKSPACE_UPLOAD = 1024 ** 3


class UploadLimitMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        limit = {"/api/bundle": MAX_MODEL_UPLOAD + 1024 ** 2, "/api/workspace": MAX_WORKSPACE_UPLOAD}.get(scope.get("path"))
        if scope["type"] != "http" or scope.get("method") != "POST" or limit is None:
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        try:
            size = int(headers[b"content-length"]) if b"content-length" in headers else 0
            if size < 0:
                raise ValueError
        except ValueError:
            return await JSONResponse({"error": "Invalid upload size"}, status_code=400)(scope, receive, send)
        if size > limit:
            return await JSONResponse({"error": "Upload exceeds the configured limit"}, status_code=413)(scope, receive, send)
        total = 0
        started = False
        async def bounded_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > limit:
                raise HTTPException(413, "Upload exceeds the configured limit")
            return message
        async def watched_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)
        try:
            await self.app(scope, bounded_receive, watched_send)
        except HTTPException as exc:
            if started:
                raise
            await JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)(scope, receive, send)


async def save_model_upload(upload, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"model_{uuid4().hex}.zip"
    total = 0
    try:
        with path.open("xb") as output:
            while data := await upload.read(1024 * 1024):
                total += len(data)
                if total > MAX_MODEL_UPLOAD:
                    raise HTTPException(413, "Model bundle exceeds the upload limit")
                output.write(data)
        if not total:
            raise HTTPException(400, "Empty bundle")
        return path
    except BaseException:
        path.unlink(missing_ok=True)
        raise


async def save_workspace_upload(request, directory):
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/octet-stream":
        raise HTTPException(415, "Send the workspace ZIP as application/octet-stream")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"workspace_{uuid4().hex}.zip"
    total = 0
    try:
        with path.open("xb") as output:
            async for data in request.stream():
                total += len(data)
                if total > MAX_WORKSPACE_UPLOAD:
                    raise HTTPException(413, "Workspace exceeds the upload limit")
                output.write(data)
        if not total:
            raise HTTPException(400, "Empty workspace")
        return path
    except BaseException:
        path.unlink(missing_ok=True)
        raise
