from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator

from peanut_logging import get_logger
from peanut_core.stop import StopRequest

_logger = get_logger("interactive_shell.ntfy")

DEFAULT_NTFY_SERVER = "https://ntfy.sh"

_MAX_BACKOFF_SECONDS = 30.0

# A message whose text is exactly this token is a control
# instruction, not a prompt: it cancels the currently running
# request (the remote equivalent of pressing Escape), or is
# acknowledged and swallowed when nothing is running.
STOP_TOKEN = "!stop"


class NtfyIO:
    """Reads prompts from, and publishes answers to, an ntfy.sh topic.

    Used in place of the terminal when --ntfy-topic is given: the
    interactive shell blocks on the topic's JSON message stream
    instead of stdin, and answers are POSTed back to the same topic
    so they arrive as push notifications wherever it's subscribed
    (phone, desktop, the ntfy CLI, ...).

    The topic name is the only thing standing between a stranger and
    this session's answers on a public ntfy.sh server, so it should
    be an unguessable string, not something like "mcpeanut".
    """

    def __init__(
        self,
        topic: str,
        *,
        server: str = DEFAULT_NTFY_SERVER,
        timeout: float = 90.0,
    ) -> None:

        self.topic = topic
        self.server = server.rstrip("/")
        self.timeout = timeout

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    def next_prompt(self) -> str | None:
        """Block until a usable message arrives on the topic.

        Always returns a prompt eventually rather than giving up:
        the stream disconnects periodically by design (idle
        timeouts, network blips), and that's not the same as the
        session ending. There's no terminal EOF equivalent here, so
        this never returns None — the interactive loop keeps this
        source alive until the process is killed.
        """

        backoff = 1.0

        while True:

            try:
                for line in self._stream_lines():

                    prompt = self._extract_message(line)

                    if prompt:
                        return prompt

                # The server closed the stream cleanly; reconnect
                # immediately rather than treating it as a failure.

            except (urllib.error.URLError, TimeoutError, OSError) as exc:

                _logger.warning(
                    "ntfy stream disconnected; reconnecting.",
                    extra={
                        "event": "ntfy_stream_disconnected",
                        "topic": self.topic,
                        "error": str(exc),
                    },
                )

                time.sleep(backoff)
                backoff = min(backoff * 2, _MAX_BACKOFF_SECONDS)
                continue

            backoff = 1.0

    def _stream_lines(self) -> Iterator[bytes]:

        url = f"{self.server}/{self.topic}/json"

        with urllib.request.urlopen(url, timeout=self.timeout) as response:
            yield from response

    @staticmethod
    def _extract_message(line: bytes) -> str | None:

        line = line.strip()

        if not line:
            return None

        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            return None

        # ntfy also emits "open" and "keepalive" events on the same
        # stream; only "message" events carry a user-sent message.
        if payload.get("event") != "message":
            return None

        message = payload.get("message")

        if not isinstance(message, str):
            return None

        message = message.strip()

        return message or None

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    def publish(self, text: str, *, title: str | None = None) -> None:
        """Send `text` to the topic as a push notification.

        Best-effort: a failed publish is logged, not raised, since
        losing one notification shouldn't take down the session —
        the next prompt still arrives over the same stream.
        """

        url = f"{self.server}/{self.topic}"
        headers = {"Content-Type": "text/plain; charset=utf-8"}

        if title:
            headers["Title"] = title

        request = urllib.request.Request(
            url,
            data=text.encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout):
                pass
        except (urllib.error.URLError, OSError) as exc:

            _logger.warning(
                "Failed to publish to ntfy topic.",
                extra={
                    "event": "ntfy_publish_failed",
                    "topic": self.topic,
                    "error": str(exc),
                },
            )


class NtfyStopWatcher:
    """Watch an ntfy topic for the stop token and set a StopRequest.

    The session's main stream is blocked inside the provider call
    while a run is active, so a push of "!stop" wouldn't be noticed
    until the run finished. This watcher opens its own stream to the
    topic on a daemon thread and cancels the in-flight run as soon as
    the token arrives — the remote equivalent of pressing Escape at
    the terminal.

    Like KeyStopWatcher, it exists only while a run is active:
    started just before the run, stopped right after.
    """

    def __init__(
        self,
        source: NtfyIO,
        stop: StopRequest,
        *,
        token: str = STOP_TOKEN,
    ) -> None:
        self._source = source
        self._stop = stop
        self._token = token
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def watching(self) -> bool:
        return self._thread is not None

    def start(self) -> None:
        if self._thread is not None:
            return

        self._done.clear()

        self._thread = threading.Thread(
            target=self._run,
            name="mcpeanut-ntfy-stop",
            daemon=True,
        )

        self._thread.start()

    def stop(self) -> None:
        self._done.set()

        if self._thread is not None:
            thread, self._thread = self._thread, None
            thread.join(timeout=1.0)

    def _run(self) -> None:
        try:
            for line in self._source._stream_lines():

                if self._done.is_set():
                    return

                message = self._source._extract_message(line)

                if message and message == self._token:
                    self._stop.request_stop()
                    return

        except (urllib.error.URLError, TimeoutError, OSError):
            # A dropped stream here is normal (idle timeouts,
            # network blips), not an error: the stop simply won't
            # be noticed this time, and the run's next checkpoint
            # still handles it cooperatively.
            return
