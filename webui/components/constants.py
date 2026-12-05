"""Constants shared by the WebUI page modules."""

from app.services import material_upload as material_upload_service
from app.services import voice


DEFAULT_CHATTERBOX_BASE_URL = "http://127.0.0.1:4123/v1"
DEFAULT_CHATTERBOX_MODEL = "chatterbox"
DEFAULT_CHATTERBOX_VOICES = ["default-Female"]
DEFAULT_KOKORO_BASE_URL = "http://127.0.0.1:8880/v1"
DEFAULT_KOKORO_MODEL = "kokoro"
# empty = ask the server for its voice list (GET {base_url}/audio/voices)
DEFAULT_KOKORO_VOICES: list[str] = []
DEFAULT_VOXCPM_BASE_URL = voice.VOXCPM_DEFAULT_BASE_URL
DEFAULT_VOXCPM_VOICE = voice.VOXCPM_DEFAULT_VOICE
VOXCPM_REFERENCE_AUDIO_SESSION_KEY = "voxcpm_reference_audio"
VOXCPM_REFERENCE_AUDIO_ERROR_SESSION_KEY = "voxcpm_reference_audio_error"
VOXCPM_PROMPT_AUDIO_SESSION_KEY = "voxcpm_prompt_audio"
VOXCPM_PROMPT_AUDIO_ERROR_SESSION_KEY = "voxcpm_prompt_audio_error"
VOXCPM_PROMPT_TEXT_SESSION_KEY = "voxcpm_prompt_text_input"
VOXCPM_HIGH_FIDELITY_SESSION_KEY = "voxcpm_high_fidelity_enabled"
VOXCPM_SEPARATE_PROMPT_AUDIO_SESSION_KEY = "voxcpm_separate_prompt_audio_enabled"
VOXCPM_PROMPT_EXAMPLE_MODE_SESSION_KEY = "voxcpm_prompt_example_mode"
ONBOARDING_TOUR_KEY = "reelforge-onboarding-v1"
CUSTOM_LLM_ENDPOINT_ID = "custom"
VOICE_MODE_TTS = "tts"
VOICE_MODE_UPLOAD = "upload"
VOICE_MODE_NONE = "none"
LOOMLOOM_MAX_POLL_FAILURES = 5
# The WebUI groups video sources by material capability, but still stores the
# original video_source values underneath. The AI video group and the settings page
# share the same business order: partner providers first, in the order Metaso, OFox,
# Shengsuan Cloud, Volcano Engine, Infistar, followed by the other services. This
# keeps both entry points in the same order without changing field semantics in
# config.toml, task history or API requests, so existing users need no config
# migration.
VIDEO_SOURCE_GROUPS = {
    "stock_video": ("pexels", "pixabay", "coverr", "aigei"),
    "ai_video": (
        "metaso_minimax",
        "ofox",
        "loomloom",
        "volcengine_seedance",
        "infistar",
        "jalapeno",
        "wavespeed",
        "muapi",
        "useapi",
    ),
    "ai_image": ("openai_image", "codex_image", "useapi_image"),
    "local": ("local",),
}
# Upload-Post manages API keys and publishing users on two separate pages, and the
# publishing user name is not the login email. Keeping these URLs in one place keeps
# the localized texts from drifting apart by each hardcoding its own URL, and lets
# users complete first-time setup and later account maintenance directly from the
# WebUI.
UPLOAD_POST_API_KEYS_URL = "https://app.upload-post.com/api-keys"
UPLOAD_POST_MANAGE_USERS_URL = "https://app.upload-post.com/manage-users"
# Material settings and the video source help text share the sign-up URL, so the
# link in the two places stays consistent.
OFOX_URL = "https://ofox.ai/"
# The "Report a bug" menu item and the sidebar's help link open the issue tracker.
ISSUES_URL = "https://github.com/amithgopakumar/ReelForge/issues"
# "Default" is a WebUI-only sentinel; it is never written to config.toml or passed
# to FFmpeg. When video_codec is not configured, the backend keeps using the stable
# libx264. Keeping a separate sentinel distinguishes "follow the project's default
# policy" from "the user explicitly pinned libx264", so the default policy can be
# changed safely in the future.
DEFAULT_VIDEO_CODEC_OPTION = "__default__"
# LoomLoom's capability API only returns model IDs and display names, not prices.
# Only reference prices confirmed by users are maintained here, to help with model
# selection; the final cost is settled by the actual model calls. The aliases cover
# both the current display names and common model IDs. New models that are not
# listed simply return an empty price, which does not affect selection or quoting.
LOOMLOOM_VIDEO_MODEL_PRICES = (
    (("veo31fast", "googleveo31fastpreview"), "¥0.700/sec", "¥0.700/sec"),
    (
        (
            "tongyiwanxiang22i2vfastlora",
            "tongyiwanxiang22t2vfastlora",
            "wanx22i2vfastlora",
            "wanx22t2vfastlora",
        ),
        "¥0.350–0.770/clip",
        "¥0.350/clip (480P); ¥0.770/clip (720P)",
    ),
    (("jimeng30t2v720p",), "¥0.230/sec", "¥0.230/sec"),
    (("jimeng30provideo",), "¥1.000/sec", "¥1.000/sec"),
    (("veo3", "googleveo3"), "¥1.400/sec", "¥1.400/sec"),
    (("veo31", "googleveo31"), "¥1.400/sec", "¥1.400/sec"),
    (
        ("klingv2",),
        "¥10.00–20.00/clip",
        "¥10.00/clip (5 sec); ¥20.00/clip (10 sec)",
    ),
    (
        ("klingv21master",),
        "¥10.00–20.00/clip",
        "¥10.00/clip (5 sec); ¥20.00/clip (10 sec)",
    ),
    (
        ("viduq3pro",),
        "¥0.440–1.000/sec",
        "¥0.440/sec (540P); ¥0.940/sec (720P); ¥1.000/sec (1080P)",
    ),
)
DEFAULT_SUBTITLE_SETTINGS = {
    "subtitle_enabled": True,
    "font_name": "NotoSans-Bold.ttf",
    "subtitle_position": "bottom",
    "subtitle_display_mode": "sentence",
    "subtitle_animation": "none",
    "custom_position": 70.0,
    "text_fore_color": "#FFFFFF",
    "font_size": 60,
    "stroke_color": "#000000",
    "stroke_width": 1.5,
    "subtitle_background_enabled": False,
    "subtitle_background_color": "#000000",
    "rounded_subtitle_background": False,
}
LOCAL_MATERIAL_EXTENSIONS = set(material_upload_service.SUPPORTED_MATERIAL_EXTENSIONS)
CUSTOM_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
# Script languages offered in the WebUI: English and the supported Indian languages.
SCRIPT_LANGUAGE_NAMES = {
    "en-US": "English (US)",
    "en-IN": "English (India)",
    "hi-IN": "Hindi",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
}
support_locales = list(SCRIPT_LANGUAGE_NAMES)
# Edge/Azure voices offered in the WebUI, matched as voice-name prefixes: every English
# accent plus the Indian languages above.
SUPPORTED_VOICE_LOCALES = ("en-", "hi-IN", "ta-IN", "te-IN", "kn-IN", "ml-IN")
# Voice preview sentences for voice languages that have no WebUI translation file.
# Edge returns no audio for text a voice cannot read, so each voice previews in its
# own language.
VOICE_PREVIEW_SAMPLES = {
    "hi": "यह आवाज़ परीक्षण के लिए एक उदाहरण वाक्य है।",
    "ta": "இது குரல் சோதனைக்கான ஒரு எடுத்துக்காட்டு வாக்கியம்.",
    "te": "ఇది వాయిస్ పరీక్ష కోసం ఒక ఉదాహరణ వాక్యం.",
    "kn": "ಇದು ಧ್ವನಿ ಪರೀಕ್ಷೆಗಾಗಿ ಒಂದು ಉದಾಹರಣೆ ವಾಕ್ಯ.",
    "ml": "ഇത് ശബ്ദ പരിശോധനയ്ക്കുള്ള ഒരു ഉദാഹരണ വാക്യമാണ്.",
}
