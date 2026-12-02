"""Person 3: parse Camera-PrIMuS semantic tokens into sounding MIDI events."""

from __future__ import annotations

from omr.contracts import MidiPlayback, TokenSequence


def tokens_to_playback(tokens: TokenSequence) -> MidiPlayback:
    """Track clef, key, time signature, accidentals, dots, and ties.

    A ``tie`` between two identical pitches becomes one sustained event.
    The result lists sounding notes and the path of the written ``.mid`` file.
    """
    raise NotImplementedError("Person 3: tokens_to_playback is not implemented")
