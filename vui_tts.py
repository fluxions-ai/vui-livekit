"""A LiveKit `tts.TTS` for Vui (fluxions.ai).

Streams audio from Vui's hosted TTS (`POST /vui/v1/tts`, raw s16le @ 24 kHz) so
Vui's voices can be used in any LiveKit pipeline or via `session.say(...)`.

    from livekit.agents import AgentSession
    from vui_tts import VuiTTS

    session = AgentSession(
        stt=..., llm=...,
        tts=VuiTTS(api_key="<FLUXIONS_KEY>", voice="maeve"),
    )

Standalone smoke test (writes out.wav):

    export FLUXIONS_KEY=...
    uv run python vui_tts.py "Hello from Vui."
"""

from __future__ import annotations

import aiohttp
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    tts,
    utils,
)

SAMPLE_RATE = 24000
NUM_CHANNELS = 1
BASE_URL = "https://api.fluxions.ai"


async def list_voices(api_key: str, base_url: str = BASE_URL) -> list[dict]:
    """Fetch the available Vui voices (GET /vui/voices).

    Returns a list of dicts with at least a "voice_id" (e.g. "maeve.h736bab09a").
    See https://fluxions.ai/docs for the full API.
    """
    async with aiohttp.ClientSession() as http:
        async with http.get(
            f"{base_url.rstrip('/')}/vui/voices", headers={"Authorization": api_key}
        ) as r:
            r.raise_for_status()
            return (await r.json()).get("voices", [])


class VuiTTS(tts.TTS):
    def __init__(
        self,
        *,
        api_key: str,
        voice: str = "maeve",
        temperature: float = 0.9,
        base_url: str = BASE_URL,
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
        )
        if not api_key:
            raise ValueError("VuiTTS requires an api_key (FLUXIONS_KEY)")
        self._api_key = api_key
        self._voice = voice
        self._temperature = temperature
        self._base_url = base_url.rstrip("/")
        self._resolved: str | None = None

    async def _voice_id(self, http: aiohttp.ClientSession) -> str:
        # Voice ids look like "maeve.h736bab09a"; resolve a short name once.
        if self._resolved:
            return self._resolved
        if "." in self._voice:
            self._resolved = self._voice
            return self._resolved
        async with http.get(
            f"{self._base_url}/vui/voices", headers={"Authorization": self._api_key}
        ) as r:
            r.raise_for_status()
            voices = (await r.json()).get("voices", [])
        for v in voices:
            vid = v.get("voice_id", "")
            if vid == self._voice or vid.split(".")[0] == self._voice:
                self._resolved = vid
                return vid
        raise ValueError(f"voice {self._voice!r} not found in {[v.get('voice_id') for v in voices]}")

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> "ChunkedStream":
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class ChunkedStream(tts.ChunkedStream):
    def __init__(self, *, tts: VuiTTS, input_text: str, conn_options: APIConnectOptions):
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: VuiTTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=SAMPLE_RATE,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",  # raw s16le from the Vui stream
        )
        try:
            async with aiohttp.ClientSession() as http:
                voice = await self._tts._voice_id(http)
                payload = {
                    "voice": voice,
                    "input": self.input_text,
                    "temperature": self._tts._temperature,
                    "response_format": "pcm",
                    "stream": True,
                }
                async with http.post(
                    f"{self._tts._base_url}/vui/v1/tts",
                    json=payload,
                    headers={"Authorization": self._tts._api_key},
                    timeout=aiohttp.ClientTimeout(
                        total=None, sock_connect=self._conn_options.timeout
                    ),
                ) as resp:
                    if resp.status != 200:
                        raise APIStatusError(
                            (await resp.text())[:200] or "vui tts error",
                            status_code=resp.status,
                        )
                    async for chunk in resp.content.iter_chunked(4096):
                        if chunk:
                            output_emitter.push(chunk)
            output_emitter.flush()
        except aiohttp.ClientError as e:
            raise APIConnectionError() from e


# --- standalone smoke test: writes out.wav --------------------------------

if __name__ == "__main__":
    import asyncio
    import os
    import sys
    import wave

    # `uv run python vui_tts.py voices`  -> list available voices
    if len(sys.argv) > 1 and sys.argv[1] == "voices":
        async def show() -> None:
            for v in await list_voices(os.environ["FLUXIONS_KEY"]):
                print(v["voice_id"])
        asyncio.run(show())
        sys.exit(0)

    text = sys.argv[1] if len(sys.argv) > 1 else "Hi, this is Vui running through LiveKit."

    async def main() -> None:
        engine = VuiTTS(api_key=os.environ["FLUXIONS_KEY"], voice=os.getenv("VUI_VOICE", "maeve"))
        pcm = bytearray()
        async for ev in engine.synthesize(text):
            pcm += bytes(ev.frame.data)
        with wave.open("out.wav", "wb") as w:
            w.setnchannels(NUM_CHANNELS)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(pcm)
        print(f"wrote out.wav  ({len(pcm)} bytes, ~{len(pcm) / 2 / SAMPLE_RATE:.2f}s)")

    asyncio.run(main())
