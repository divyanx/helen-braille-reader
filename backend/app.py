"""
BrailleVision backend — stateless FastAPI service shared by all clients (iOS now,
Android/web later). The only stateful, scored thing here is recognition, which is
isolated behind `recognizer.recognize()` so the engine can be swapped (stub ->
AngelinaReader RetinaNet -> classical OpenCV) without changing the HTTP contract.
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from recognizer import recognize, recognize_multi, engine_name
import chat

app = FastAPI(title="BrailleVision API", version="0.1.0")

# Wide-open CORS: clients are native apps and (later) a web app; no cookies/auth.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Cell(BaseModel):
    bbox: list[float]  # [x, y, w, h] in pixels
    dots: str          # e.g. "1-3-5" raised-dot positions, or "" if unknown
    char: str          # decoded character for this cell


class RecognizeResponse(BaseModel):
    text: str
    cells: list[Cell]
    lines: int
    engine: str
    confidence: float
    orientation: int = 0
    corrected: str | None = None
    note: str | None = None


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    doc_text: str = ""
    history: list[ChatTurn] = []


class ChatResponse(BaseModel):
    answer: str
    configured: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "engine": engine_name(), "chat_configured": chat.is_configured()}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    """Answer a question grounded on the recognized page text."""
    history = [t.model_dump() for t in req.history]
    text = chat.answer(req.question, req.doc_text, history)
    return ChatResponse(answer=text, configured=chat.is_configured())


@app.post("/recognize", response_model=RecognizeResponse)
async def recognize_endpoint(image: UploadFile = File(...)) -> RecognizeResponse:
    """Image (a cropped/deskewed Braille page) -> recognized English text."""
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Expected an image upload")
    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty image")
    # DEBUG: keep the last received frame so we can tune on real captures.
    try:
        with open("/tmp/last_capture.jpg", "wb") as f:
            f.write(data)
    except Exception:
        pass
    # Return raw recognition immediately; the client requests LLM cleanup
    # separately via /correct so the UI never blocks on the language model.
    result = recognize(data)
    return RecognizeResponse(**result)


@app.post("/recognize_multi", response_model=RecognizeResponse)
async def recognize_multi_endpoint(images: list[UploadFile] = File(...)) -> RecognizeResponse:
    """Multi-frame consensus recognition from a burst of frames."""
    frames = [await im.read() for im in images]
    frames = [f for f in frames if f]
    if not frames:
        raise HTTPException(status_code=400, detail="No images")
    result = recognize_multi(frames)
    return RecognizeResponse(**result)


class CorrectRequest(BaseModel):
    text: str


class CorrectResponse(BaseModel):
    corrected: str
    readable: bool = True


@app.post("/correct", response_model=CorrectResponse)
def correct_endpoint(req: CorrectRequest) -> CorrectResponse:
    """Light LLM cleanup + comprehensibility judgement (mini model)."""
    result = chat.clean(req.text)
    return CorrectResponse(corrected=result["corrected"], readable=result["readable"])
