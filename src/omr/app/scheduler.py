"""Person 4: schedule MidiPlayback events on a virtual MIDI port."""

from __future__ import annotations

from omr.contracts import MidiPlayback


def schedule_playback(playback: MidiPlayback, port_name: str = "OMR_Live_Out") -> None:
    """Send note_on (0x90) at ``start_sec`` and note_off (0x80) at the end of each event.

    Timing uses ``time.perf_counter()`` drift compensation on the virtual ALSA
    port ``OMR_Live_Out``. FluidSynth is the fallback when no DAW is open.
    """
    raise NotImplementedError("Person 4: schedule_playback is not implemented")
