"""Lazy speech recognition and synthesis interfaces."""

from .pipeline import SpeechPipeline, SpeechResult, SpeechSegment, StreamEvent, process_voice_input, stream_audio, transcribe_audio, synthesize_speech

__all__ = ["SpeechPipeline", "SpeechResult", "SpeechSegment", "StreamEvent", "process_voice_input", "stream_audio", "transcribe_audio", "synthesize_speech"]
