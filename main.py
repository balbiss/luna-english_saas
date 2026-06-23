from __future__ import annotations

import asyncio
import json
import traceback
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from google import genai
from google.genai import types

BASE_DIR        = Path(__file__).resolve().parent
API_CONFIG_PATH = BASE_DIR / "config" / "api_keys.json"
PROMPT_PATH     = BASE_DIR / "core" / "prompt.txt"
LIVE_MODEL      = "models/gemini-2.5-flash-native-audio-preview-12-2025"

SEND_SAMPLE_RATE    = 16000
RECEIVE_SAMPLE_RATE = 24000


def _get_api_key() -> str:
    return json.loads(API_CONFIG_PATH.read_text(encoding="utf-8"))["gemini_api_key"]


def _load_prompt() -> str:
    try:
        return PROMPT_PATH.read_text(encoding="utf-8")
    except Exception:
        return "You are Luna, a fun English teacher for children. Be encouraging and patient."


app = FastAPI()
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


@app.get("/")
async def index():
    return FileResponse(str(BASE_DIR / "static" / "index.html"))


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("[Luna] Client connected")

    client = genai.Client(
        api_key=_get_api_key(),
        http_options={"api_version": "v1beta"}
    )

    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        output_audio_transcription={},
        input_audio_transcription={},
        system_instruction=_load_prompt(),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name="Puck"
                )
            )
        ),
    )

    try:
        async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
            print("[Luna] Gemini session started")

            async def receive_from_client():
                """Recebe áudio do browser e envia ao Gemini."""
                try:
                    while True:
                        data = await ws.receive_bytes()
                        await session.send_realtime_input(
                            media={"data": data, "mime_type": "audio/pcm;rate=16000"}
                        )
                except WebSocketDisconnect:
                    print("[Luna] Client disconnected")

            async def send_to_client():
                """Recebe áudio do Gemini e envia ao browser."""
                try:
                    async for response in session.receive():
                        if response.data:
                            await ws.send_bytes(response.data)

                        if response.server_content:
                            sc = response.server_content
                            if sc.output_transcription and sc.output_transcription.text:
                                txt = sc.output_transcription.text.strip()
                                if txt:
                                    await ws.send_json({"type": "transcript", "speaker": "luna", "text": txt})
                            if sc.input_transcription and sc.input_transcription.text:
                                txt = sc.input_transcription.text.strip()
                                if txt:
                                    await ws.send_json({"type": "transcript", "speaker": "child", "text": txt})
                except Exception as e:
                    print(f"[Luna] Send error: {e}")

            await asyncio.gather(receive_from_client(), send_to_client())

    except Exception as e:
        print(f"[Luna] Session error: {e}")
        traceback.print_exc()
    finally:
        print("[Luna] Session ended")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
