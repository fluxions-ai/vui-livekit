"""A LiveKit `RealtimeModel` for Vui (fluxions.ai).

Connects to the Vui realtime WebSocket and adapts it to LiveKit's
`RealtimeSession` event model. Vui does ASR + LLM + TTS + VAD + barge-in
server-side; LiveKit just carries audio and renders the turns.
"""

from __future__ import annotations

import asyncio
import json
import weakref
from dataclasses import dataclass

import aiohttp
from livekit import rtc
from livekit.agents import llm, utils
from livekit.agents.types import NOT_GIVEN, NotGivenOr

VUI_MIC_RATE = 16000   # what Vui wants on the mic leg
VUI_OUT_RATE = 24000   # what Vui sends back
NUM_CHANNELS = 1


@dataclass
class _Generation:
    """One agent turn: a single message with streamed text + audio."""

    message_id: str
    text_ch: utils.aio.Chan[str]
    audio_ch: utils.aio.Chan[rtc.AudioFrame]
    msg_ch: utils.aio.Chan[llm.MessageGeneration]
    fnc_ch: utils.aio.Chan[llm.FunctionCall]


class VuiRealtimeModel(llm.RealtimeModel):
    def __init__(self, *, url: str, token: str, voice: NotGivenOr[str] = NOT_GIVEN) -> None:
        super().__init__(
            capabilities=llm.RealtimeCapabilities(
                message_truncation=False,
                turn_detection=True,       # Vui runs server-side VAD
                user_transcription=True,   # Vui emits committed_asr/user.transcript
                auto_tool_reply_generation=False,
                audio_output=True,
                manual_function_calls=False,
            )
        )
        self._url = url
        self._token = token
        self._voice = voice
        self._sessions: weakref.WeakSet[VuiRealtimeSession] = weakref.WeakSet()

    def session(self) -> "VuiRealtimeSession":
        sess = VuiRealtimeSession(self)
        self._sessions.add(sess)
        return sess

    async def aclose(self) -> None:
        for s in list(self._sessions):
            await s.aclose()


class VuiRealtimeSession(llm.RealtimeSession):
    def __init__(self, model: VuiRealtimeModel) -> None:
        super().__init__(model)
        self._model = model
        self._send_q: asyncio.Queue[bytes | str | None] = asyncio.Queue()
        self._input_resampler: rtc.AudioResampler | None = None
        self._current: _Generation | None = None
        self._reply_futs: list[asyncio.Future[llm.GenerationCreatedEvent]] = []
        self._closed = False
        self._chat_ctx = llm.ChatContext.empty()
        self._tools = llm.ToolContext.empty()
        self._main_atask = asyncio.create_task(self._run(), name="vui-realtime")

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools

    # ---- lifecycle --------------------------------------------------------

    async def _run(self) -> None:
        url = f"{self._model._url}?token={self._model._token}"
        try:
            async with aiohttp.ClientSession() as http:
                async with http.ws_connect(url, max_msg_size=0) as ws:
                    # First frame MUST be session.update (Vui reads it with a
                    # 2s timeout). greet=True gives us an opening turn; the
                    # client has its own AEC in LiveKit, so disable echo_guard.
                    update: dict = {"type": "session.update", "greet": True, "echo_guard": False}
                    if utils.is_given(self._model._voice):
                        update["voice"] = self._model._voice
                    await ws.send_str(json.dumps(update))

                    writer = asyncio.create_task(self._writer(ws))
                    try:
                        await self._reader(ws)
                    finally:
                        await self._enqueue(None)  # stop writer
                        await utils.aio.cancel_and_wait(writer)
        except Exception as e:
            if not self._closed:
                self.emit("error", llm.RealtimeError(f"vui realtime connection failed: {e}"))
        finally:
            self._finish_generation()

    async def _writer(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        while True:
            item = await self._send_q.get()
            if item is None:
                break
            if isinstance(item, str):
                await ws.send_str(item)
            else:
                await ws.send_bytes(item)

    async def _reader(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                self._on_audio(msg.data)
            elif msg.type == aiohttp.WSMsgType.TEXT:
                self._on_event(json.loads(msg.data))
            elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                break

    async def _enqueue(self, item: bytes | str | None) -> None:
        await self._send_q.put(item)

    # ---- inbound: Vui -> LiveKit ---------------------------------------

    def _on_audio(self, data: bytes) -> None:
        if self._current is None:
            self._start_generation()
        frame = rtc.AudioFrame(
            data=data,
            sample_rate=VUI_OUT_RATE,
            num_channels=NUM_CHANNELS,
            samples_per_channel=len(data) // 2,
        )
        try:
            self._current.audio_ch.send_nowait(frame)
        except utils.aio.ChanClosed:
            pass

    def _on_event(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "vad_start":
            # User started speaking -> barge-in signal LiveKit acts on.
            self.emit("input_speech_started", llm.InputSpeechStartedEvent())
        elif t == "vad_stop":
            self.emit(
                "input_speech_stopped",
                llm.InputSpeechStoppedEvent(user_transcription_enabled=True),
            )
        elif t in ("committed_asr", "user.transcript"):
            text = ev.get("text") or ev.get("transcript") or ""
            if text:
                self.emit(
                    "input_audio_transcription_completed",
                    llm.InputTranscriptionCompleted(
                        item_id=utils.shortuuid("user_"),
                        transcript=text,
                        is_final=True,
                    ),
                )
        elif t == "agent.sentence":
            text = ev.get("text") or ""
            if self._current is None:
                self._start_generation()
            if text:
                try:
                    self._current.text_ch.send_nowait(text + " ")
                except utils.aio.ChanClosed:
                    pass
        elif t == "agent.done":
            self._finish_generation()
        elif t == "barge_in":
            # Server cut the agent off; end the current turn's streams.
            self._finish_generation()
        elif t == "error":
            self.emit("error", llm.RealtimeError(str(ev.get("message") or ev)))
        # session.created / partial_asr / audio.flush / billing -> ignored

    def _start_generation(self) -> None:
        gen = _Generation(
            message_id=utils.shortuuid("vui_"),
            text_ch=utils.aio.Chan(),
            audio_ch=utils.aio.Chan(),
            msg_ch=utils.aio.Chan(),
            fnc_ch=utils.aio.Chan(),
        )
        self._current = gen

        modalities: asyncio.Future[list] = asyncio.Future()
        modalities.set_result(["text", "audio"])
        gen.msg_ch.send_nowait(
            llm.MessageGeneration(
                message_id=gen.message_id,
                text_stream=gen.text_ch,
                audio_stream=gen.audio_ch,
                modalities=modalities,
            )
        )

        ev = llm.GenerationCreatedEvent(
            message_stream=gen.msg_ch,
            function_stream=gen.fnc_ch,
            user_initiated=False,
            response_id=gen.message_id,
        )
        # Satisfy a pending generate_reply()/say() if one is waiting.
        while self._reply_futs:
            fut = self._reply_futs.pop(0)
            if not fut.done():
                ev.user_initiated = True
                fut.set_result(ev)
                break
        self.emit("generation_created", ev)

    def _finish_generation(self) -> None:
        gen, self._current = self._current, None
        if gen is None:
            return
        for ch in (gen.text_ch, gen.audio_ch, gen.fnc_ch, gen.msg_ch):
            if not ch.closed:
                ch.close()

    # ---- outbound: LiveKit -> Vui --------------------------------------

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        for f in self._resample(frame):
            asyncio.ensure_future(self._enqueue(bytes(f.data)))

    def push_video(self, frame: rtc.VideoFrame) -> None:
        pass

    def _resample(self, frame: rtc.AudioFrame):
        if self._input_resampler and frame.sample_rate != self._input_resampler._input_rate:
            self._input_resampler = None
        if self._input_resampler is None and (
            frame.sample_rate != VUI_MIC_RATE or frame.num_channels != NUM_CHANNELS
        ):
            self._input_resampler = rtc.AudioResampler(
                input_rate=frame.sample_rate,
                output_rate=VUI_MIC_RATE,
                num_channels=NUM_CHANNELS,
            )
        if self._input_resampler:
            yield from self._input_resampler.push(frame)
        else:
            yield frame

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.Tool]] = NOT_GIVEN,
    ) -> "asyncio.Future[llm.GenerationCreatedEvent]":
        # Vui drives turns itself (greeting on connect, auto-reply after VAD).
        # We can't force an arbitrary reply over the native protocol, so this
        # future resolves with the next turn Vui produces.
        fut: asyncio.Future[llm.GenerationCreatedEvent] = asyncio.Future()
        if self._current is not None:
            # A turn is already in flight -> attach to it immediately.
            ev = llm.GenerationCreatedEvent(
                message_stream=self._current.msg_ch,
                function_stream=self._current.fnc_ch,
                user_initiated=True,
                response_id=self._current.message_id,
            )
            fut.set_result(ev)
        else:
            self._reply_futs.append(fut)
        return fut

    def interrupt(self) -> None:
        # Server-side VAD already cancels Vui on user speech; just end the
        # local turn so playback stops.
        self._finish_generation()

    def truncate(self, **kwargs) -> None:
        pass

    def commit_audio(self) -> None:
        pass

    def clear_audio(self) -> None:
        pass

    def start_user_activity(self) -> None:
        pass

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        self._chat_ctx = chat_ctx

    async def update_instructions(self, instructions: str) -> None:
        # Vui runs its own persona ("soul"); nothing to push over the native WS.
        pass

    async def update_tools(self, tools: list[llm.Tool]) -> None:
        pass

    def update_options(self, **kwargs) -> None:
        pass

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._enqueue(json.dumps({"type": "session.close"}))
        await self._enqueue(None)
        await utils.aio.cancel_and_wait(self._main_atask)


# --- console demo: `uv run python vui_realtime.py console` -------------------

if __name__ == "__main__":
    import os

    from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli

    async def entrypoint(ctx: JobContext):
        model = VuiRealtimeModel(
            url=os.getenv("VUI_REALTIME_URL", "wss://api.fluxions.ai/v1/realtime"),
            token=os.environ["FLUXIONS_KEY"],
            voice=os.getenv("VUI_VOICE") or NOT_GIVEN,
        )
        session = AgentSession(llm=model)
        await session.start(agent=Agent(instructions="You are Vui."), room=ctx.room)

    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
