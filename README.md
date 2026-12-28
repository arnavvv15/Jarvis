# Jarvis

A private voice assistant for Windows. Say "Jarvis", then talk.

Your voice is turned into text on your own laptop. It is never uploaded.

## What it can do

- **Laptop:** open and close apps, websites and files, change the volume, take screenshots, set timers
- **Spotify:** play a song by name (needs Spotify Premium)
- **Conversation:** ask questions or get advice
- **Web:** "Look up..." reads the top pages and tells you what they say
- **Screen:** "What's on my screen?" is answered by a model running on your laptop
- **Memory:** "Remember that..." and your class timetable, saved on your laptop

Say "Jarvis" while it's talking to interrupt it. The X only hides the window, so it still listens for its name. Say "Jarvis, shut down" to quit.

## What stays on the laptop

| Stays on the laptop | Goes online |
| --- | --- |
| Your voice | The text of conversations, to Google Gemini |
| Screen pictures and answers about them | The words of web searches, to search engines |
| What you ask it to remember, and your timetable | Text from public web pages it reads, to Gemini |
| Your files | Song requests, to Spotify |

## Setup

You need Windows, Python 3 and about 5 GB of free space.

1. Download this repo and run `setup.bat`.
2. Get a free API key from [Google AI Studio](https://aistudio.google.com) and paste it into `config.json`, between the quotes after `gemini_api_key`.
3. Run `start.bat`. The first start takes a few minutes.
4. Say "Jarvis" five times when it asks, so it learns your voice.

To play songs by name, make an app in the [Spotify developer dashboard](https://developer.spotify.com/dashboard) with the redirect address `http://127.0.0.1:8888/callback`, then put its client ID in `config.json`.

## How it works

| Part | Built with |
| --- | --- |
| Hearing its name | openWakeWord models, matched to five examples of your voice |
| Speech to text | faster-whisper, with Silero to detect speech |
| Voice | Kokoro |
| Screen questions | Qwen3-VL through Ollama |
| Conversation | Gemini API |
| Window | pywebview, with the orb drawn in WebGL |

`jarvis.py` is the assistant and `ui.html` is the window.
