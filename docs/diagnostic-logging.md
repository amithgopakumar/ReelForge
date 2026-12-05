# Diagnostic Logging

In the WebUI, go to **Settings → Interface Settings → Diagnostic logging**, choose a
log level, optionally enable **Trace API request parameters**, and click **Apply
logging settings**. The settings take effect immediately for the current service,
including subsequent logs of tasks that are already running; all browser sessions of
the same service share them. Enabling **Hide Log** only hides the logs in the
interface; it does not turn off terminal output.

The API, CLI and WebUI use the same configuration:

```toml
[diagnostics]
log_level = "INFO"
log_requests = false
```

`log_level` accepts TRACE, DEBUG, INFO, SUCCESS, WARNING, ERROR or CRITICAL.
When omitted, the existing top-level `log_level` is used, which defaults to DEBUG.
Manual edits to the file require a restart. **Apply** in the WebUI only updates the
current process immediately; it does not remotely change other API or CLI processes.

Request tracing is a separate switch and can be enabled even at the ERROR level. It
is off by default and records:

- Request ID, HTTP method, redacted URL, and length-limited request parameters.
- Response status (when available) and duration, or the exception type on failure.
- LLM SDK call parameters. These are the SDK inputs, not the raw JSON the SDK
  ultimately sends; automatic retries inside the SDK are not shown individually. For
  streaming requests, the duration only covers obtaining the response or stream
  object and does not include the subsequent download time.

Tracing covers the material, video, speech, publishing, sign-in and other requests
the project makes explicitly with `requests`, as well as script calls to
OpenAI-compatible APIs, Azure OpenAI, Qwen, Gemini and LiteLLM.
It does not capture the browser's own network traffic, inbound API bodies, CLI
subprocesses, the Edge TTS WebSocket, or other SDK-internal transports. The regular
application log and the log levels of third-party SDKs are not controlled by the same
switch.

Request headers, response bodies and uploaded file contents are never logged. Keys,
tokens, cookies, passwords and signature fields are masked, all URL query parameter
values are hidden, and audio/video, base64 and similar content is omitted. Raw
unstructured request bodies are not logged. **Prompts and other business parameters
may appear in the logs**, so turn tracing off after troubleshooting and still check
the logs for private content before sharing them. Diagnostics never send logs
anywhere, and never start, retry or replay any additional requests.

CLI logs still go to stderr, and stdout stays machine-readable JSON. WebUI task logs
keep the existing per-thread filtering and line limit, and switching the level does
not remove the log handlers of running tasks.
