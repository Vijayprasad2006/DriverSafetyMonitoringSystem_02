"""Audio alarm with graceful fallback when no audio device is available."""
from .paths import MUSIC_WAV


class AlarmPlayer:
    """Wraps pygame's mixer. `play()` is non-stuttering: it only (re)starts the
    clip when nothing is already playing. Safe to construct on machines with no
    audio device — it degrades to a no-op and exposes `.error`.
    """

    def __init__(self, wav_path=MUSIC_WAV, volume=0.8):
        self.available = False
        self.error = None
        self._mixer = None
        try:
            from pygame import mixer
            mixer.init()
            mixer.music.load(wav_path)
            mixer.music.set_volume(volume)
            self._mixer = mixer
            self.available = True
        except Exception as exc:  # no device, missing file, driver issue
            self.error = str(exc)

    def set_volume(self, volume):
        if self.available:
            self._mixer.music.set_volume(volume)

    def play(self):
        if self.available and not self._mixer.music.get_busy():
            self._mixer.music.play()

    def stop(self):
        if self.available:
            self._mixer.music.stop()
