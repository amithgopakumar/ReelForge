<div align="center">

# ReelForge

### An All-in-One AI Generator for Reels and YouTube Videos

Provide a video <b>topic</b> or <b>keyword</b>, and ReelForge will generate the script, match footage, create subtitles and background music, and produce an HD reel or a full YouTube video.

[![Version](https://img.shields.io/badge/version-1.0.0-blue)](https://github.com/amithgopakumar/ReelForge)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)](#build-the-desktop-app)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/github/license/amithgopakumar/ReelForge)](LICENSE)

[Releases](https://github.com/amithgopakumar/ReelForge/releases) | [Issues](https://github.com/amithgopakumar/ReelForge/issues)

</div>

## Screenshots 🖥️

<h4 align="center">WebUI</h4>

![](docs/webui-en.jpg)

<h4 align="center">API</h4>

![](docs/api.jpg)

---

## Features 🎯

### Creation Workflows

- [x] Use **AI Agent, WebUI, API, or CLI** workflows for quick creation or automated production
- [x] Go from a topic to script, voiceover, footage, subtitles, music, and editing automatically, while retaining control over every stage
- [x] Switch between **Reel / Short** and **YouTube Video**: a YouTube video is landscape `16:9`, 2–15 minutes long, written section by section, and comes with a title, description, tags, chapter timestamps, and a thumbnail
- [x] Generate multiple output variants in batches, review task history, and import or export generation settings and API keys
- [x] Track progress through script generation, voiceover, footage downloads, clip processing, and final rendering

### Scripts and Model Providers

- [x] Use a ChatGPT subscription through [OpenAI - Codex](docs/codex-provider.md), with device-code sign-in and a dynamic model selector
- [x] Explicitly choose [ChatGPT Native OAuth](docs/chatgpt-provider.md) for official app authorization and account-specific models; account/workspace eligibility and a local browser/runtime are required
- [x] Generate or rewrite video scripts with AI in **English and Indian languages** (Hindi, Tamil, Telugu, Kannada, Malayalam), or supply a complete custom script
- [x] Use leading providers including [Kimi / Moonshot AI](https://platform.kimi.ai), [OpenAI](https://platform.openai.com/api-keys), [Google Gemini](https://aistudio.google.com/app/apikey), [DeepSeek](https://platform.deepseek.com/api_keys), [Alibaba Cloud Qwen](https://qwen.ai/apiplatform), [Microsoft Azure OpenAI](https://portal.azure.com/#view/Microsoft_Azure_ProjectOxford/CognitiveServicesHub/~/OpenAI), [ByteDance VolcEngine Ark](https://console.volcengine.com/ark), [xAI Grok](https://console.x.ai/), [MiniMax](https://platform.minimax.io/), [Muse Spark](https://dev.meta.ai/docs/authentication), [iFlytek Spark](https://maas.xfyun.cn/), and [Xiaomi MiMo](https://platform.xiaomimimo.com/docs/en-US/quick-start/first-api-call)
- [x] Connect through [APIXO AI](https://apixo.ai/dashboard/api-keys), [APINEBULA](https://apinebula.ai/), Jalapeno Cloud, [Infistar](https://infistar.cc/keys), [Fluxion AI](https://fluxionai.space/register?source=github), [Cheaper Inference](https://cheaperinference.com/signup), [Requesty](https://app.requesty.ai/api-keys), [FutureInfra](https://futureinfra.ai/console/?screen=ai-router), [Y-API](https://y-api.bestvirtualgoods.com/app/keys), [Opper](https://platform.opper.ai), [onomeo](https://onomeo.com/dashboard), [EmpirioLabs AI](https://platform.empiriolabs.ai/dashboard/api-keys), [Runcrate](https://www.runcrate.ai/dashboard/api-keys), [CloudGPU](https://cloudgpu.app), [cheapaimodel](https://console.cheapaimodel.ai/keys), [Shengsuan Cloud](https://www.shengsuanyun.com/), [APIMart](https://apimart.ai/), [Cloudflare AI Gateway](https://dash.cloudflare.com/), [Alibaba ModelScope](https://modelscope.cn/docs/model-service/API-Inference/intro), [AIHubMix](https://aihubmix.com/), [AIML API](https://aimlapi.com/app/keys), [EvoLink](https://evolink.ai/dashboard/keys), [OpenRouter](https://openrouter.ai/settings/keys), [API Route](https://www.api-route.com/), [Kimi Code](https://www.kimi.ai/code), [Ollama](https://ollama.com/), [OneAPI](https://github.com/songquanpeng/one-api), [LiteLLM](https://docs.litellm.ai/docs/providers), [Groq](https://console.groq.com/keys), [Pollinations AI](https://enter.pollinations.ai/), and other compatible gateways or local runtimes

### Video and Image Footage

- [x] Upload your own **local images and videos**, or get HD stock footage from [Pexels (free)](https://www.pexels.com/api/), [Pixabay (free)](https://pixabay.com/api/docs/), and [Coverr](https://coverr.co/developers?ctx=header_navigation)
- [x] Generate `768P` or `2K` source footage with [Metaso MiniMax H3](https://metaso.cn/minimax-h3/), with 4–15 second clips in `9:16`, `16:9`, or `1:1`
- [x] Review a quote and confirm the charge to generate multiple clips with [Shengsuan Cloud LoomLoom AI Video](https://www.shengsuanyun.com/), then combine them with the project's voiceover, subtitle, and editing workflow
- [x] Generate AI video footage through [Infistar](https://infistar.cc/keys) and Jalapeno Cloud
- [x] Use the native [Volcano Engine Ark Seedance](https://console.volcengine.com/ark/region:ark+cn-beijing/apikey) integration to generate cohesive visuals from individual script segments
- [x] Turn script keywords into original video footage with [WaveSpeed AI](https://wavespeed.ai)
- [x] Access Seedance, Wan, and other text-to-video models through [OFox](https://ofox.ai) with a single API key
- [x] Generate 3–12 second AI video materials through the asynchronous [MuAPI](https://muapi.ai) text-to-video API, with configurable endpoint, aspect ratio, resolution, and polling
- [x] Supports [useapi.net](https://useapi.net/docs/api-google-flow-v1) AI video (Veo 3.1 and Gemini Omni Flash on your own Google AI plan through Google Flow or [Google Vids](https://useapi.net/docs/api-google-vids-v1), with free 1080p upscaling of clips up to 10 seconds on paid plans; [Kling](https://useapi.net/docs/api-kling-v1) on your own Kling AI account; Seedance on your own [Dreamina](https://useapi.net/docs/api-dreamina-v1) account), plus Nano Banana images on your own Google AI plan and Kling images on your own Kling AI account
- [x] Connect [OpenAI-compatible text-to-image](https://platform.openai.com/docs/guides/image-generation) services, custom image gateways, or the included [local SDXL image server](docs/local-image-server/README.md); choose static or slow-zoom motion for local and generated images
- [x] Use [OpenAI - Codex image generation](docs/codex-provider.md) with the shared ChatGPT sign-in and a separate image model selector; the account and selected model must have image-generation access
- [x] Adjust clip duration, playback speed, and transitions; choose crop-to-fill or letterbox fitting and random or sequential footage order
- [x] Optionally use [TwelveLabs](https://playground.twelvelabs.io/) to rerank stock-footage search terms by video topic

### Voiceover, Subtitles, and Background Music

- [x] Choose automatic voiceover, uploaded audio, or no voiceover, with voice samples and full narration previews
- [x] Use **Edge TTS (free, no API key required)**, Azure Speech, SiliconFlow, Google Gemini, Xiaomi MiMo, MiniMax, ElevenLabs, Chatterbox, Kokoro, Fish Audio, ModelBest VoxCPM, and other voice services
- [x] Clone voices from reference audio with ModelBest VoxCPM, and control Edge TTS narration pauses with tags such as `[pause: 2s]`
- [x] Generate subtitles from TTS timestamps or local Whisper transcription, with sentence or word-by-word display, pop-up spring animation, and configurable font, position, color, size, outline, and background style
- [x] Use random music, preview preset songs, or upload local tracks; generate video-matched music with [Sonilo](https://platform.sonilo.com/dashboard) or [ElevenLabs Video-to-Music](https://elevenlabs.io/), with independent volume control

### Output and Publishing

- [x] Export portrait `9:16 (1080×1920)`, landscape `16:9 (1920×1080)`, or square `1:1 (1080×1080)` videos
- [x] Publish completed videos directly to **TikTok, Instagram, YouTube Shorts, and YouTube** (long videos are posted with their generated title, description, chapters, and tags)
- [x] Generate publishing titles, captions, and hashtags with an LLM, and configure YouTube visibility and whether the video is made for kids
- [x] Use the separate [local video project CLI](docs/video-projects.md) to revise scenes, compare versions, and reuse unchanged render artifacts

## System Requirements 📦

- Recommended platforms: Windows 10+, macOS 11+, or a mainstream Linux distribution
- Local deployment requires Python 3.11 or later; Python 3.11 is recommended
- A GPU is not required, but it is recommended if you want faster local transcription, faster video processing, or smoother batch generation

| Item | Minimum      | Recommended  | Optimal    |
| ---- | ------------ | ------------ | ---------- |
| CPU  | 4 cores      | 6 to 8 cores | 8+ cores   |
| RAM  | 4 GB         | 8 GB         | 16+ GB     |
| GPU  | Not required | 4+ GB VRAM   | 8+ GB VRAM |

- If you mainly rely on cloud LLMs, cloud TTS, and online material sources, CPU and RAM matter more than GPU
- If you use `faster-whisper`, batch generation, or heavier local processing, a GPU will improve throughput noticeably

## Quick Start 🚀

### Recommended Paths

- To use the desktop app, [build it for your system](#build-the-desktop-app)
- If you do not want to install or configure the project manually: generate videos with an AI Agent
- If you already have Python and want a direct installation: [install with pip from GitHub](#install-with-pip-from-github)
- For source deployment or development: use `uv` to manage the environment and dependencies
- If you want a more isolated runtime: use Docker deployment

### Build the Desktop App

No ready-made desktop downloads are published yet. Build the app from source on
your system; every platform needs uv and Rust 1.90 or later. See
[Build from Source](desktop/README.md#build-from-source) for each system's full
requirements.

| System | Build command | Result |
| --- | --- | --- |
| macOS 14 or later (Apple Silicon) | `REELFORGE_MEDIA_TOOLS_DIRECTORY=/path/to/ffprobe-bin sh desktop/build-macos.sh` | `storage/desktop/target/release/bundle/macos/ReelForge.app` |
| Windows (x64) | `powershell -File desktop/build-windows.ps1 -MediaToolsDirectory 'C:\ffmpeg\bin'` | `storage/desktop/windows-x64/dist/` |
| Ubuntu 22.04 (x64) | `REELFORGE_MEDIA_TOOLS_DIRECTORY=/path/to/ffprobe-bin sh desktop/build-ubuntu.sh` | `storage/desktop/ubuntu/` |

### Generate Videos with an AI Agent

If your AI Agent can read Skill documents and operate a local terminal, send it the prompt below. The Agent will install and configure ReelForge, generate the video, and return the video file path. It will ask only for required API keys that are not already configured. This workflow currently supports macOS and Windows.

```text
Use this Skill: https://raw.githubusercontent.com/amithgopakumar/ReelForge/main/docs/skill/SKILL.md
Create a video with the topic "How AI is changing everyday life."
```

### Run in Google Colab

Want to try ReelForge without setting up a local environment? Run it directly in Google Colab!

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amithgopakumar/ReelForge/blob/main/docs/ReelForge.ipynb)

## Installation & Deployment 📥

### Install with pip from GitHub

ReelForge is not published on PyPI. Install it straight from the GitHub repository
with pip, or from a local clone (see the source deployment steps below).
Requires Python 3.11 or later; Python 3.11 is recommended.

**① Create and activate a virtual environment**

macOS / Linux:

```shell
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**② Install and start**

```shell
python -m pip install git+https://github.com/amithgopakumar/ReelForge
reelforge webui
```

To install from a local clone instead, run `python -m pip install .` in the project
directory.

The WebUI opens in your browser automatically. Use `reelforge webui --port 8503 --headless`
to select a port without opening a browser. For CLI video generation, see `reelforge cli --help`.

**③ Configure services and find your files**

The application creates `config.toml` on first launch. Add the required API keys
for online models, footage, or speech services in the WebUI basic settings.
The installed application stores configuration and generated files here by default:

| System  | Data directory                                            |
| ------- | --------------------------------------------------------- |
| macOS   | `~/Library/Application Support/ReelForge`                 |
| Windows | `%LOCALAPPDATA%\ReelForge`                                |
| Linux   | `~/.local/share/ReelForge`, or `$XDG_DATA_HOME/ReelForge` |

Set `REELFORGE_HOME` before launch to choose another directory. Generated videos are under
`storage/tasks` in that directory. To upgrade, activate your virtual environment and
run `python -m pip install --upgrade git+https://github.com/amithgopakumar/ReelForge`.

### Source Deployment Prerequisites

- Local deployment requires Python 3.11 or later
- On Windows, avoid project paths containing non-ASCII characters, special characters, or spaces

#### ① Clone the Project

```shell
git clone https://github.com/amithgopakumar/ReelForge.git
```

#### ② Complete the Initial Setup

On first launch, the project creates `config.toml` from `config.example.toml`, so you do not need to create the file manually. Before using cloud LLMs, online footage, or AI video services, add the corresponding API keys in the WebUI basic settings.

### Docker Deployment 🐳

#### ① Launch the Docker Container

If Docker is not installed, [download and install Docker Desktop](https://www.docker.com/products/docker-desktop/) first.
If you are using a Windows system, please refer to Microsoft's documentation:

1. [Install WSL](https://learn.microsoft.com/en-us/windows/wsl/install)
2. [Use Docker containers with WSL](https://learn.microsoft.com/en-us/windows/wsl/tutorials/wsl-containers)

Before the first start, copy `config.example.toml` to `config.toml` in the `ReelForge` directory for the container mount. Keep your existing `config.toml` if you already have one.

```shell
cd ReelForge
docker compose -f docker-compose.release.yml up
```

> The recommended default is `docker-compose.release.yml`, which pulls the prebuilt image from GitHub Container Registry: `ghcr.io/amithgopakumar/reelforge:latest`.
> If you need to build the image locally, you can still run `docker compose up`.

#### ② Access the WebUI

Open your browser and visit http://127.0.0.1:8501

#### ③ Access the API Documentation

Open your browser and visit http://127.0.0.1:8080/docs or http://127.0.0.1:8080/redoc

> The API allows same-origin browser access by default. Set the `CORS_ALLOWED_ORIGINS` environment variable only when a separate browser frontend must call the API directly from another origin, for example `http://localhost:3000,https://frontend.example.com`. CORS does not affect curl, Postman, n8n, or other server-side clients.

### Manual Deployment 📦

#### ① Create a Python Virtual Environment

Use [uv](https://docs.astral.sh/uv/) to manage the Python environment and dependencies. The project supports Python 3.11 or later; the example below uses Python 3.11.

```shell
git clone https://github.com/amithgopakumar/ReelForge.git
cd ReelForge
uv python install 3.11
uv sync --frozen
```

If you are not using `uv` yet, you can still use `venv + pip`.

```shell
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Notes:

- `pyproject.toml` is now the primary dependency manifest.
- `uv.lock` pins the resolved environment, so `uv sync --frozen` is recommended by default.
- `requirements.txt` is kept only for legacy `pip`-based installation.

#### ② Launch the WebUI 🌐

Note that you need to execute the following commands in the `root directory` of the ReelForge project

###### Windows

```powershell
.\webui.bat
```

You can also run `webui.bat` in CMD.
`webui.bat` uses Python from the project's `.venv` when available. If no project Python is found but `uv` is installed, it automatically falls back to `uv run streamlit`.
To allow other devices on your LAN to access the WebUI, run `set REELFORGE_WEBUI_HOST=0.0.0.0` before running `webui.bat`.

###### macOS or Linux

```shell
sh webui.sh
```

The script automatically uses the project virtual environment or `uv` and selects an available local port. To allow access from other devices on your LAN, run:

```shell
REELFORGE_WEBUI_HOST=0.0.0.0 sh webui.sh
```

After launching, the browser will open automatically

#### ③ Launch the API Service 🚀

```shell
uv run python main.py
```

If you have already activated the virtual environment manually, you can still run:

```shell
python main.py
```

The API listens on `127.0.0.1` by default, so only this computer can reach it. To allow other devices on your LAN, first set `api_key` in `config.toml` (clients then send it in the `x-api-key` header), and then start the API with `REELFORGE_API_HOST=0.0.0.0` (or set `listen_host = "0.0.0.0"` in `config.toml`).

#### ④ Pure CLI Mode (No Browser) ⌨️

If you cannot use a browser or port forwarding, generate videos directly from the
command line. The simplest complete generation command is:

```shell
uv run python cli.py --video-subject "How AI is changing everyday life"
```

To make a landscape YouTube video instead of a reel, choose the format and a target
length in minutes (2–15). The task folder then also holds `thumbnail-1.jpg`,
`youtube.json` (title, description, tags, chapters), and `youtube-description.txt`:

```shell
uv run python cli.py --video-subject "How AI is changing everyday life" --video-format youtube --target-minutes 8
```

Subtitle style and voiceover options resolve in this order: **explicit CLI option >
saved `[ui]` value in `config.toml` > built-in default**. Other generation settings,
such as background music, video count, and paragraph count, are not inherited from
the WebUI. If the WebUI is set to use uploaded audio, pass `--custom-audio-file`
explicitly, since the uploaded path is not persisted.

For the complete command reference, parameter descriptions, and usage instructions,
run:

```shell
uv run python cli.py --help
```

To run several tasks sequentially, pass a UTF-8 JSON array or JSONL manifest. CLI
options act as defaults, and each object overrides fields from `VideoParams`:

```json
[
  { "video_subject": "How solar panels work" },
  { "video_subject": "How wind turbines work", "video_aspect": "16:9" }
]
```

```shell
uv run python cli.py --batch-file ./tasks.json --stop-at video
```

The manifest is resolved from the current working directory. Relative
`custom_audio_file` and local `video_materials[].url` values inside it are resolved
from the manifest's directory; file paths supplied as CLI defaults keep their normal
current-working-directory semantics. A manifest is limited to 100 tasks and 1 MiB.
All entries are validated before the first task starts, tasks continue after an
individual runtime failure, and the command prints one JSON summary when finished.
The summary contains `total`, `succeeded`, `failed`, and `tasks`; each task entry has
`index`, `task_id`, `status`, `result`, `failed_stage`, and `error`.

## Voiceover, Subtitles, and Background Music 🎙️

### Voice Synthesis

ElevenLabs speech speed depends on the selected model. The default `eleven_multilingual_v2` accepts 0.7×–1.2×; select `eleven_v3` for the wider 0.25×–4.0× REST range. ReelForge reports unsupported selections before sending a generation request and preserves the selected rate without clamping. Non-default speeds on `eleven_v4`/`eleven_v4_turbo` are unsupported. Other model IDs use a conservative 0.7×–1.2× validation range; this does not guarantee that every model supports the speed setting. If the provider returns `invalid_voice_settings`, generation stops without retrying and shows its explanation. Live v2/v3 validation takes precedence over the broader range described in the [official voice-settings reference](https://github.com/elevenlabs/skills/blob/main/text-to-speech/references/voice-settings.md).

**Azure TTS V1** in the WebUI is powered by **Edge TTS** and is free to use without an API key. ReelForge also supports **Azure TTS V2**, **SiliconFlow TTS**, **Google Gemini TTS**, **Xiaomi MiMo TTS**, **MiniMax TTS**, **ElevenLabs TTS**, self-hosted **Chatterbox TTS**, self-hosted **Kokoro TTS**, **Fish Audio TTS**, [ModelBest VoxCPM TTS](https://platform.modelbest.cn/console/docs/api/audio), and a no-voice mode.

Select a provider and voice in the WebUI, then follow the on-screen instructions for any required credentials. Edge TTS does not require an API key; [Azure TTS V2](https://portal.azure.com/) and other cloud providers require credentials from their respective platforms. See the available Edge TTS voices in the [voice list](./docs/voice-list.txt).

ModelBest VoxCPM requires an API key and a model ID with the `speech_synthesis` capability. Its SSE response streams WAV audio, which ReelForge automatically converts to the MP3 used by the video pipeline. In addition to standard text-to-speech, the WebUI can clone speaker identity from optional reference audio. High-fidelity delivery reuses that clip with its exact transcript by default, or accepts a separate performance example, and sends `prompt_audio` plus `prompt_text` to continue its pacing, emotion, and pronunciation. The WebUI can use the local Whisper configuration to create an editable transcript draft. Uploads are limited to 20 MiB and each converted WAV to 5 MiB. Reference material is scoped to the current browser session and task and is not written to configuration, presets, task history, or logs.

### Subtitle Generation

Two subtitle generation modes are available:

- **edge**: Uses TTS timestamps, runs quickly without a GPU, and is the default mode.
- **whisper**: Uses local `faster-whisper` transcription when a more accurate subtitle timeline is needed. The model is downloaded on first use.

Set `subtitle_provider` in `config.toml` to switch modes. Whisper uses the approximately 3 GB `large-v3` model by default. To use the smaller and faster, approximately 1.6 GB `large-v3-turbo` model:

```toml
[app]
subtitle_provider = "whisper"

[whisper]
model_size = "large-v3-turbo"
```

> On first use, Whisper automatically downloads the model from Hugging Face. If the automatic download fails, download `whisper-large-v3` manually from [Hugging Face](https://huggingface.co/Systran/faster-whisper-large-v3).

After extracting the model, place the entire directory in `.\ReelForge\models`. The final path should be `.\ReelForge\models\whisper-large-v3`:

```
ReelForge
  ├─models
  │   └─whisper-large-v3
  │          config.json
  │          model.bin
  │          preprocessor_config.json
  │          tokenizer.json
  │          vocabulary.json
```

### Background Music

Background music for videos is located in the project's `resource/songs` directory.

> The current project includes some default music from YouTube videos. If there are copyright issues, please delete
> them.

### Subtitle Fonts

Fonts for rendering video subtitles are located in the project's `resource/fonts` directory, and you can also add your
own fonts. The default is Noto Sans Bold. Subtitles in Hindi, Tamil, Telugu, Kannada and Malayalam are drawn with the
matching bundled Noto Sans font for that script (SIL Open Font License, see `resource/fonts/Noto-OFL.txt`), so they
render correctly whichever Latin font you pick.

## Common Questions 🤔

<details>
<summary>RuntimeError: No ffmpeg exe could be found</summary>

Normally, ffmpeg will be automatically downloaded and detected.
However, if your environment has issues preventing automatic downloads, you may encounter the following error:

```
RuntimeError: No ffmpeg exe could be found.
Install ffmpeg on your system, or set the IMAGEIO_FFMPEG_EXE environment variable.
```

In this case, download FFmpeg from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/), extract it, and set `ffmpeg_path` to
the actual installation path.

```toml
[app]
# Please set according to your actual path, note that Windows path separators are \\
ffmpeg_path = "C:\\Users\\you\\Downloads\\ffmpeg.exe"
```

</details>

<details>
<summary>OSError: [Errno 24] Too many open files</summary>

This issue is caused by the system's limit on the number of open files. You can solve it by modifying the system's file open limit.

Check the current limit:

```shell
ulimit -n
```

If it's too low, you can increase it, for example:

```shell
ulimit -n 10240
```

</details>

<details>
<summary>Whisper model download failed</summary>

```
LocalEntryNotFoundError: Cannot find an appropriate cached snapshot folder for the specified revision on the local disk and
outgoing traffic has been disabled.
To enable repo look-ups and downloads online, pass 'local_files_only=False' as input.
```

or

```
An error occurred while synchronizing the model Systran/faster-whisper-large-v3 from the Hugging Face Hub:
An error happened while trying to locate the files on the Hub and we cannot find the appropriate snapshot folder for the
specified revision on the local disk. Please check your internet connection and try again.
Trying to load the model directly from the local cache, if it exists.
```

Solution: [See how to download the model manually from Hugging Face](#subtitle-generation)

</details>

## Feedback & Suggestions 📢

- You can submit an [issue](https://github.com/amithgopakumar/ReelForge/issues) or a [pull request](https://github.com/amithgopakumar/ReelForge/pulls).

## License 📝

Click to view the [`LICENSE`](LICENSE) file

### Editable local video projects

Use [revision-aware local projects](docs/video-projects.md) to replace prepared scene media, compare revisions and rebuild only affected stages. The opt-in CLI preserves verified artifacts and the last successful export; it makes no provider calls or automatic posts.
