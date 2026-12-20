"""Lightweight warning and alert notification module for Phase 5.

Connects collision risk results from `modules.risk_analyzer` to:
- Level-based alert messages:
  - SAFE: Normal movement.
  - CAUTION: Pedestrian nearby – Be Alert!
  - HIGH RISK: Potential Collision – Slow Down!
- Transition-based alert triggering with cooldown to prevent per-frame spam
- Optional in-memory WAV audio warnings for CAUTION and HIGH RISK
- Recent timestamped warning event log (in-memory, no database or files)
"""

import base64
import io
import math
import struct
import time
import wave
from collections import deque
from datetime import datetime
from typing import Any, Deque, Dict, List, Optional

ALERT_MESSAGES: Dict[str, str] = {
    "SAFE": "Normal movement.",
    "CAUTION": "Pedestrian nearby \u2013 Be Alert!",
    "HIGH RISK": "Potential Collision \u2013 Slow Down!",
}

ALERT_LEVEL_PRIORITY: Dict[str, int] = {
    "SAFE": 0,
    "CAUTION": 1,
    "HIGH RISK": 2,
}


def generate_tone_wav_b64(
    freq_hz: float,
    duration_s: float,
    repeat: int = 1,
    gap_s: float = 0.08,
    volume: float = 0.35,
    sample_rate: int = 22050,
) -> str:
    """Synthesize a clean sine-wave beep sequence as base64-encoded WAV."""
    samples: List[int] = []
    tone_frames = int(sample_rate * duration_s)
    fade_frames = max(1, int(sample_rate * 0.015))
    gap_frames = int(sample_rate * gap_s)

    for rep in range(repeat):
        for i in range(tone_frames):
            # Apply short linear fade-in/out to prevent clicks
            env = 1.0
            if i < fade_frames:
                env = i / fade_frames
            elif i > tone_frames - fade_frames:
                env = (tone_frames - i) / fade_frames

            sample = volume * env * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)
            samples.append(int(max(-32767, min(32767, sample * 32767))))
        if rep < repeat - 1:
            samples.extend([0] * gap_frames)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit PCM
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    return base64.b64encode(buf.getvalue()).decode("ascii")


# Precompute tiny in-memory tones once at import time
CAUTION_AUDIO_B64 = generate_tone_wav_b64(freq_hz=660.0, duration_s=0.22, repeat=1, volume=0.30)
HIGH_RISK_AUDIO_B64 = generate_tone_wav_b64(
    freq_hz=880.0, duration_s=0.18, repeat=2, gap_s=0.08, volume=0.38
)


def get_audio_html(level: str, event_token: str) -> str:
    """Return an HTML5 autoplay audio tag for CAUTION or HIGH RISK alerts."""
    if level == "HIGH RISK":
        b64_data = HIGH_RISK_AUDIO_B64
    elif level == "CAUTION":
        b64_data = CAUTION_AUDIO_B64
    else:
        return ""

    return (
        f'<audio autoplay style="display:none;" data-alert-token="{event_token}">'
        f'<source src="data:audio/wav;base64,{b64_data}" type="audio/wav">'
        f'</audio>'
    )


class AlertManager:
    """Tracks current warning state, transition history, and audio cooldowns."""

    def __init__(self, max_events: int = 10, cooldown_s: float = 3.0) -> None:
        self.max_events = max_events
        self.cooldown_s = cooldown_s
        self.reset()

    def reset(self) -> None:
        """Reset alert state, event log, and audio cooldown timestamps."""
        self.current_level: str = "SAFE"
        self.current_score: int = 0
        self.current_message: str = ALERT_MESSAGES["SAFE"]
        self.events: Deque[Dict[str, Any]] = deque(maxlen=self.max_events)
        self.last_audio_time: Dict[str, float] = {}
        self.event_counter: int = 0

    def update(
        self,
        risk_result: Dict[str, Any],
        audio_enabled: bool = False,
        now: Optional[float] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Process a frame's risk output and update alert state on transitions only."""
        level = risk_result.get("level", "SAFE")
        if level not in ALERT_MESSAGES:
            level = "SAFE"
        score = int(risk_result.get("score", 0))
        message = ALERT_MESSAGES[level]

        now_val = time.monotonic() if now is None else now
        prev_level = self.current_level
        changed = level != prev_level

        self.current_level = level
        self.current_score = score
        self.current_message = message

        play_audio = False
        audio_level: Optional[str] = None
        audio_token = ""

        if changed:
            self.event_counter += 1
            event_ts = timestamp or datetime.now().strftime("%H:%M:%S")
            self.events.appendleft(
                {
                    "id": self.event_counter,
                    "timestamp": event_ts,
                    "level": level,
                    "score": score,
                    "message": message,
                }
            )

            # Trigger optional audio only on transition into CAUTION / HIGH RISK
            # and respect cooldown to avoid repetitive alerts
            if audio_enabled and level in ("CAUTION", "HIGH RISK"):
                last_time = self.last_audio_time.get(level, -1e9)
                if (now_val - last_time) >= self.cooldown_s:
                    self.last_audio_time[level] = now_val
                    play_audio = True
                    audio_level = level
                    audio_token = f"{level}-{self.event_counter}"

        return {
            "level": self.current_level,
            "score": self.current_score,
            "message": self.current_message,
            "changed": changed,
            "play_audio": play_audio,
            "audio_level": audio_level,
            "audio_token": audio_token,
            "events": list(self.events),
            "warning_count": self.get_warning_count(),
        }

    def get_warning_count(self) -> int:
        """Return count of CAUTION and HIGH RISK events in the recent log."""
        return sum(1 for evt in self.events if evt["level"] in ("CAUTION", "HIGH RISK"))

    def get_state(self) -> Dict[str, Any]:
        """Return current alert state snapshot without modifying history."""
        return {
            "level": self.current_level,
            "score": self.current_score,
            "message": self.current_message,
            "changed": False,
            "play_audio": False,
            "audio_level": None,
            "audio_token": "",
            "events": list(self.events),
            "warning_count": self.get_warning_count(),
        }
