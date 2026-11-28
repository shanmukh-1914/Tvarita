"""Lazy Faster-Whisper recognition and configurable speech synthesis."""
import tempfile
from dataclasses import dataclass,field
from pathlib import Path
from ..config import ModelConfig
from ..registry import ModelKey,model_registry
from ..language.pipeline import LanguagePipeline
@dataclass(frozen=True)
class SpeechSegment:
    start: float
    end: float
    text: str
@dataclass(frozen=True)
class SpeechResult:
    original_transcription: str
    detected_language: str|None
    segments: tuple[SpeechSegment,...]
    model_provider: str
    translated_text: str|None=None
    errors: tuple[str,...]=()
    warnings: tuple[str,...]=()
@dataclass(frozen=True)
class StreamEvent:
    kind: str
    text: str
    start: float | None = None
    end: float | None = None
    language: str | None = None
    is_final: bool = False
    provider: str = "faster-whisper"
@dataclass
class SpeechPipeline:
    config: ModelConfig=field(default_factory=ModelConfig.from_env)
    model_size: str="small"
    compute_type: str|None=None
    vad_filter: bool=True
    chunk_seconds: int=30
    language_pipeline: LanguagePipeline|None=None
    synthesis_provider: object|None=None
    synthesis_name: str="bhashini"
    synthesis_languages: tuple[str,...]=()
    speech_speed: float=1.0
    stream_window_seconds: float=4.0
    stream_overlap_seconds: float=0.5
    def _audio_path(self,audio):
        if isinstance(audio,(str,Path)):
            path=Path(audio)
            if not path.is_file(): raise FileNotFoundError(path)
            return str(path),None
        import soundfile as sf, numpy as np
        data,rate=sf.read(audio)
        if data.ndim==2: data=data.mean(axis=1)
        peak=float(np.max(np.abs(data))) if len(data) else 0
        if peak: data=data/peak*.95
        handle=tempfile.NamedTemporaryFile(suffix=".wav",delete=False); handle.close(); sf.write(handle.name,data,rate)
        return handle.name,handle.name
    def transcribe_audio(self,audio,language=None):
        if self.chunk_seconds<1: raise ValueError("chunk_seconds must be positive")
        from faster_whisper import WhisperModel
        path,temp=self._audio_path(audio); key=ModelKey(f"faster-whisper:{self.model_size}:{self.compute_type}",self.config)
        def load(config): return WhisperModel(self.model_size,device=config.device,compute_type=self.compute_type or ("int8" if config.device=="cpu" else "float16"),download_root=str(config.cache_dir) if config.cache_dir else None,local_files_only=not config.allow_downloads)
        try:
            model=model_registry.get_or_load(key,load); segments,info=model.transcribe(path,language=language,vad_filter=self.vad_filter,beam_size=1)
            rows=tuple(SpeechSegment(float(s.start),float(s.end),s.text.strip()) for s in segments)
            return SpeechResult(" ".join(s.text for s in rows),info.language,rows,f"faster-whisper:{self.model_size}")
        finally:
            if temp: Path(temp).unlink(missing_ok=True)
    def stream_audio(self,audio_chunks,*,sample_rate=16000,language=None,chunk_seconds=None):
        """Consume mono PCM blocks and yield windowed partial then final events.

        The caller owns capture and transport. Float samples should be in [-1, 1].
        Model inference is synchronous and its wall-clock delay depends on hardware.
        """
        import numpy as np
        if sample_rate<8000 or sample_rate>192000: raise ValueError("sample_rate must be between 8000 and 192000 Hz")
        window=float(chunk_seconds or self.stream_window_seconds); overlap=float(self.stream_overlap_seconds)
        if window<=0 or overlap<0 or overlap>=window: raise ValueError("Require window > overlap >= 0")
        step=max(1,int((window-overlap)*sample_rate)); capacity=max(1,int(window*sample_rate))
        pending=np.empty(0,dtype=np.float32); offset=0.0; previous=""
        previous_segments=[]
        for chunk in audio_chunks:
            samples=np.asarray(chunk)
            if samples.ndim==2: samples=samples.mean(axis=1)
            if samples.ndim!=1: raise ValueError("Chunks must contain mono or [samples, channels] PCM")
            if samples.dtype.kind in "iu":
                scale=max(abs(np.iinfo(samples.dtype).min),np.iinfo(samples.dtype).max)
                samples=samples.astype(np.float32)/scale
            else: samples=samples.astype(np.float32)
            pending=np.concatenate((pending,samples))
            while len(pending)>=capacity:
                events,current,rows=self._stream_window(pending[:capacity],sample_rate,language,offset,previous)
                yield from events; previous=current; previous_segments=rows; offset+=step/sample_rate; pending=pending[step:]
        if len(pending):
            events,_,_=self._stream_window(pending,sample_rate,language,offset,previous,final=True)
            yield from events
    def _stream_window(self,samples,sample_rate,language,offset,previous,final=False):
        import numpy as np
        from faster_whisper import WhisperModel
        key=ModelKey(f"faster-whisper:{self.model_size}:{self.compute_type}",self.config)
        def load(config): return WhisperModel(self.model_size,device=config.device,
            compute_type=self.compute_type or ("int8" if config.device=="cpu" else "float16"),
            download_root=str(config.cache_dir) if config.cache_dir else None,
            local_files_only=not config.allow_downloads)
        model=model_registry.get_or_load(key,load)
        segments,info=model.transcribe(np.asarray(samples,dtype=np.float32),language=language,
                                       vad_filter=self.vad_filter,beam_size=1)
        rows=list(segments); text=" ".join(row.text.strip() for row in rows).strip()
        overlap_words=int(self.stream_overlap_seconds*2)
        old_tokens=previous.split(); new_tokens=text.split()
        common=0
        for length in range(min(len(old_tokens),len(new_tokens)),0,-1):
            if old_tokens[-length:]==new_tokens[:length]:
                common=length; break
        delta=" ".join(new_tokens[common:])
        events=[]
        if delta:
            end=max((float(row.end) for row in rows),default=len(samples)/sample_rate)
            events.append(StreamEvent("partial",delta,offset,offset+end,info.language,False,
                                      f"faster-whisper:{self.model_size}"))
        if final:
            final_text=" ".join((previous+" "+delta).split()).strip()
            events.append(StreamEvent("final",final_text,offset,offset+len(samples)/sample_rate,
                                      info.language,True,f"faster-whisper:{self.model_size}"))
        return events,text,rows
    def synthesize_speech(self,text,language,output_path=None):
        if not text.strip(): raise ValueError("Text must be nonempty")
        if self.synthesis_provider is None: raise RuntimeError("Configure a Bhashini or Indic TTS provider before synthesis")
        if self.synthesis_languages and language not in self.synthesis_languages: raise ValueError(f"TTS provider {self.synthesis_name} does not support {language!r}")
        audio=self.synthesis_provider.synthesize(text,language,self.speech_speed)
        if output_path is not None:
            Path(output_path).write_bytes(audio if isinstance(audio,bytes) else Path(audio).read_bytes()); return Path(output_path)
        return audio
    def process_voice_input(self,audio,preferred_language=None):
        result=self.transcribe_audio(audio,preferred_language); translated=None; errors=[]
        if preferred_language and preferred_language!=result.detected_language:
            try: translated=(self.language_pipeline or LanguagePipeline(config=self.config)).translate_text(result.original_transcription,result.detected_language,preferred_language).text
            except (ValueError,RuntimeError) as exc: errors.append(str(exc))
        return SpeechResult(result.original_transcription,result.detected_language,result.segments,result.model_provider,translated,tuple(errors),result.warnings)
def transcribe_audio(audio,language=None,**kwargs): return SpeechPipeline(**kwargs).transcribe_audio(audio,language)
def synthesize_speech(text,language,**kwargs):
    output=kwargs.pop("output_path",None); return SpeechPipeline(**kwargs).synthesize_speech(text,language,output)
def process_voice_input(audio,preferred_language=None,**kwargs): return SpeechPipeline(**kwargs).process_voice_input(audio,preferred_language)
def stream_audio(audio_chunks,**kwargs):
    pipeline_options={key:kwargs.pop(key) for key in tuple(kwargs) if key in {
        "config","model_size","compute_type","vad_filter","chunk_seconds",
        "stream_window_seconds","stream_overlap_seconds"}}
    return SpeechPipeline(**pipeline_options).stream_audio(audio_chunks,**kwargs)
