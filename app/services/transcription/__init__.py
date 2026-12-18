from app.core.config import Settings
from app.services.transcription.base import Segment, Transcriber, TranscriptionJob, TranscriptionResult


def create_transcriber(settings: Settings) -> Transcriber:
    if settings.transcription_provider == "groq":
        from app.services.transcription.groq import GroqWhisperTranscriber

        return GroqWhisperTranscriber(settings)
    from app.services.transcription.deepgram import DeepgramTranscriber

    return DeepgramTranscriber(settings)


__all__ = ["Segment", "Transcriber", "TranscriptionJob", "TranscriptionResult", "create_transcriber"]
