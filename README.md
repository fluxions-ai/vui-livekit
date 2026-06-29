# Vui × LiveKit

A [LiveKit Agents](https://docs.livekit.io/agents/) `RealtimeModel` for **Vui**
([fluxions.ai](https://fluxions.ai)) — drop Vui into any LiveKit voice agent.

Vui is a full speech-to-speech agent: it runs ASR + LLM + TTS + turn-taking +
barge-in **server-side**. This wrapper (`vui_realtime.py`, one file) connects to
Vui's realtime WebSocket and adapts it to LiveKit's `RealtimeSession`, so LiveKit
just carries mic audio in and plays the reply out.

## Run

```sh
export FLUXIONS_KEY=...        # your fluxions.ai API key
uv run python vui_realtime.py console
```

Talk into your mic — the agent greets you, replies, and you can interrupt it
(barge-in). `console` uses your local mic/speakers; no LiveKit server needed.

## Use in your own agent

```python
from livekit.agents import AgentSession
from vui_realtime import VuiRealtimeModel

session = AgentSession(llm=VuiRealtimeModel(
    url="wss://api.fluxions.ai/v1/realtime",
    token="<FLUXIONS_KEY>",
))
# ... session.start(agent=..., room=...)
```

## Just the voice (TTS)

`vui_tts.py` is a LiveKit `tts.TTS` for Vui's voices — use it in any
STT→LLM→TTS pipeline or with `session.say(...)`:

```python
from vui_tts import VuiTTS

tts = VuiTTS(api_key="<FLUXIONS_KEY>", voice="maeve")
```

Quick standalone check (writes `out.wav`):

```sh
export FLUXIONS_KEY=...
uv run python vui_tts.py "Hello from Vui."
```

### List voices

```sh
uv run python vui_tts.py voices        # maeve.h736bab09a, harry.h736bab09a, ...
```

```python
from vui_tts import list_voices
voices = await list_voices("<FLUXIONS_KEY>")   # GET /vui/voices
```

Or straight from the API:

```sh
curl -H "Authorization: $FLUXIONS_KEY" https://api.fluxions.ai/vui/voices
```

Full API reference: **https://fluxions.ai/docs**

## Config

| env | default |
|---|---|
| `FLUXIONS_KEY` | *(required)* — auth token, sent as `?token=` |
| `VUI_REALTIME_URL` | `wss://api.fluxions.ai/v1/realtime` |
| `VUI_VOICE` | server default |

## How it works

Vui's realtime endpoint speaks its own protocol (binary PCM + JSON events), not
the OpenAI-realtime schema, so it needs this small adapter rather than LiveKit's
stock OpenAI plugin. The mapping:

| Vui | → LiveKit |
|---|---|
| binary PCM (24 kHz) | generation audio stream |
| `agent.sentence` | generation text stream |
| `agent.done` / `barge_in` | end of turn |
| `vad_start` | `input_speech_started` (barge-in) |
| `committed_asr` | `input_audio_transcription_completed` |
| mic in (any rate) | resampled → 16 kHz → Vui |
