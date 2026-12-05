# ReelForge Desktop

The desktop version uses Tauri to run the existing Streamlit workspace. The app bundle includes Python, the project dependencies, FFmpeg, ffprobe and the default resources.

| System | Package | How to start |
| --- | --- | --- |
| macOS 14 or later, Apple Silicon | `ReelForge-v<version>-macos-arm64.zip` | Unzip and open `ReelForge.app`; you can also move it to Applications. |
| Windows x64 | `ReelForge-v<version>-windows-x64.zip` | Extract the whole folder and double-click `ReelForge.exe`. Regular user permissions are enough for everyday use. |
| Ubuntu 22.04 x64 | `ReelForge-v<version>-ubuntu-x64.zip` | Extract with `unzip`, then run `bin/reelforge-desktop` inside the folder. |

- macOS uses the system-provided WKWebView.
- Windows requires the WebView2 Runtime already installed on the system. The portable package includes the required Visual C++ runtime.
- Ubuntu requires the system GTK 3 and WebKitGTK 4.1 runtime libraries.
- Cloud features require network access and the corresponding API keys. Whisper model weights can be downloaded on first use. Services such as Redis, Ollama and Kokoro are only needed when you use the corresponding features.

## Window and Storage

The default window is 1360 × 930 logical pixels and shrinks automatically when less space is available. Four columns are shown once the viewport reaches 1360 pixels wide. On macOS, closing the window lets you reopen it from the Dock; quit with `⌘Q`. On Windows, closing the window asks you to confirm quitting.

Finished videos, the material cache and temporary files are stored in `ReelForge/storage` under Documents by default. Open or change the storage folder in **Settings → General**. The change takes effect after a restart, and existing files stay in the original folder. App settings and the startup log `backend.log` are in each platform's user data directory. For development and testing, set `REELFORGE_HOME` to an absolute path to use a separate data directory.

## Build from Source

Run the commands from the project root. Every platform needs uv and Rust 1.90 or later.

### macOS

Requires the Xcode Command Line Tools, Tauri CLI 2, and a standalone arm64 `ffprobe` that runs on macOS 14. The build uses the `ffmpeg` bundled with `imageio-ffmpeg` from the Python lock file.

```sh
REELFORGE_MEDIA_TOOLS_DIRECTORY=/path/to/ffprobe-bin sh desktop/build-macos.sh
```

The app is generated at `storage/desktop/target/release/bundle/macos/ReelForge.app`. Local source builds use ad-hoc signing.

### Windows

Requires the Rust `x86_64-pc-windows-msvc` target, the Visual Studio x64 C++ tools and redistributable runtime, and a folder containing the Windows x64 `ffmpeg.exe` and `ffprobe.exe`. Run from the Visual Studio x64 Developer Command Prompt:

```powershell
powershell -File desktop/build-windows.ps1 -MediaToolsDirectory 'C:\ffmpeg\bin'
```

The portable folder and ZIP are generated in `storage/desktop/windows-x64/dist/`; use `-OutputRoot` to choose another folder.

### Ubuntu

Requires a C compiler, pkg-config, zip, the GTK 3 and WebKitGTK 4.1 development libraries, and a standalone Linux x64 `ffprobe` that runs on Ubuntu 22.04.

```sh
REELFORGE_MEDIA_TOOLS_DIRECTORY=/path/to/ffprobe-bin sh desktop/build-ubuntu.sh
```

The archive is generated in `storage/desktop/ubuntu/`.

## Official Releases

- On macOS, sign the app and its bundled native code with a Developer ID Application certificate and submit it for Apple notarization. Staple the notarization ticket to the `.app`, then create the final ZIP.
- On Windows, apply a timestamped Authenticode signature to the final `ReelForge.exe`, and create the portable ZIP only after the signature verifies.
- Generate SHA-256 checksums for each platform's final downloads. Extract and launch each package on its target system to confirm the workspace and the bundled media tools work.
