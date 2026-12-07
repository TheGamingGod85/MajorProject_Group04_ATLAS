import { useCallback, useEffect, useRef, useState } from 'react'
import { Mic, MicOff, Square, Volume2, VolumeX } from 'lucide-react'
import { Button } from '@/components/ui/button'

const MIN_HOLD_MS = 250
const PREFERRED_MIME_TYPES = [
  'audio/webm;codecs=opus',
  'audio/webm',
  'audio/ogg;codecs=opus',
  'audio/mp4',
]

function pickMimeType(): string {
  if (typeof MediaRecorder === 'undefined') return ''
  for (const mime of PREFERRED_MIME_TYPES) {
    if (MediaRecorder.isTypeSupported(mime)) return mime
  }
  return ''
}

function blobToBase64(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onloadend = () => {
      const result = typeof reader.result === 'string' ? reader.result : ''
      const comma = result.indexOf(',')
      resolve(comma >= 0 ? result.slice(comma + 1) : '')
    }
    reader.onerror = () => reject(reader.error ?? new Error('Failed to encode audio'))
    reader.readAsDataURL(blob)
  })
}

export interface VoiceReplyPayload {
  text: string
  audio_b64: string | null
  mime_type: string | null
  provider: string
  use_browser_tts: boolean
}

export function usePushToTalk({
  enabled,
  voiceEnabled = true,
  pttMode = 'hold',
  globalPttEnabled = true,
  onSendAudio,
}: {
  enabled: boolean
  voiceEnabled?: boolean
  pttMode?: 'hold' | 'toggle'
  globalPttEnabled?: boolean
  onSendAudio: (audioB64: string, mimeType: string) => void
}) {
  const [voiceState, setVoiceState] = useState<VoiceState>('idle')
  const [audioLevel, setAudioLevel] = useState(0)
  const [elapsedMs, setElapsedMs] = useState(0)
  const [muted, setMuted] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  const [globalRegistered, setGlobalRegistered] = useState(false)

  const holdingRef = useRef(false)
  const cancelledRef = useRef(false)
  const startTimeRef = useRef(0)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const chunksRef = useRef<BlobPart[]>([])
  const audioCtxRef = useRef<AudioContext | null>(null)
  const rafRef = useRef<number | null>(null)
  const timerRef = useRef<number | null>(null)

  const playbackAudioRef = useRef<HTMLAudioElement | null>(null)
  const onSendRef = useRef(onSendAudio)
  const mutedRef = useRef(muted)
  useEffect(() => {
    onSendRef.current = onSendAudio
    mutedRef.current = muted
  }, [onSendAudio, muted])

  const cleanupCapture = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current)
      rafRef.current = null
    }
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {})
      audioCtxRef.current = null
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop()
      }
      streamRef.current = null
    }
    recorderRef.current = null
    setAudioLevel(0)
    setElapsedMs(0)
  }, [])

  const stopPlayback = useCallback(() => {
    if (playbackAudioRef.current) {
      playbackAudioRef.current.pause()
      playbackAudioRef.current.src = ''
      playbackAudioRef.current = null
    }
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel()
    }
    setVoiceState((prev) => (prev === 'speaking' ? 'idle' : prev))
  }, [])

  const playVoiceReply = useCallback(
    (payload: VoiceReplyPayload) => {
      if (mutedRef.current || !payload.text) {
        setVoiceState('idle')
        return
      }
      stopPlayback()

      if (payload.audio_b64 && payload.mime_type) {
        const audio = new Audio(`data:${payload.mime_type};base64,${payload.audio_b64}`)
        playbackAudioRef.current = audio
        setVoiceState('speaking')
        audio.onended = () => {
          if (playbackAudioRef.current === audio) playbackAudioRef.current = null
          setVoiceState((prev) => (prev === 'speaking' ? 'idle' : prev))
        }
        audio.onerror = () => {
          if (playbackAudioRef.current === audio) playbackAudioRef.current = null
          setVoiceState((prev) => (prev === 'speaking' ? 'idle' : prev))
        }
        void audio.play().catch(() => {
          if (playbackAudioRef.current === audio) playbackAudioRef.current = null
          setVoiceState((prev) => (prev === 'speaking' ? 'idle' : prev))
        })
        return
      }

      if (payload.use_browser_tts && 'speechSynthesis' in window) {
        const utter = new SpeechSynthesisUtterance(payload.text)
        utter.rate = 1.02
        setVoiceState('speaking')
        utter.onend = () => setVoiceState((prev) => (prev === 'speaking' ? 'idle' : prev))
        utter.onerror = () => setVoiceState((prev) => (prev === 'speaking' ? 'idle' : prev))
        window.speechSynthesis.speak(utter)
      }
    },
    [stopPlayback],
  )

  const finishRecording = useCallback((cancel: boolean) => {
    holdingRef.current = false
    cancelledRef.current = cancel
    const rec = recorderRef.current
    if (rec && rec.state !== 'inactive') {
      rec.stop()
    } else {
      cleanupCapture()
      setVoiceState('idle')
    }
  }, [cleanupCapture])

  const startRecording = useCallback(async () => {
    if (!enabled || !voiceEnabled) return
    if (holdingRef.current || recorderRef.current) return
    if (!navigator.mediaDevices?.getUserMedia) {
      setNotice('Microphone capture is unavailable in this environment.')
      return
    }

    // Instant barge-in: stop ongoing TTS audio as soon as push-to-talk starts.
    stopPlayback()
    setNotice(null)
    holdingRef.current = true
    cancelledRef.current = false
    chunksRef.current = []

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      })

      // If user released Ctrl+Space while waiting for mic stream, abort cleanly.
      if (!holdingRef.current) {
        for (const track of stream.getTracks()) track.stop()
        return
      }

      streamRef.current = stream
      const mimeType = pickMimeType()
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream)
      recorderRef.current = recorder
      startTimeRef.current = Date.now()
      setElapsedMs(0)
      setVoiceState('recording')

      timerRef.current = window.setInterval(() => {
        setElapsedMs(Date.now() - startTimeRef.current)
      }, 100)

      // Live audio level meter via Web Audio AnalyserNode (visual feedback only, no VAD).
      try {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
        const ctx = new AudioCtx()
        audioCtxRef.current = ctx
        const source = ctx.createMediaStreamSource(stream)
        const analyser = ctx.createAnalyser()
        analyser.fftSize = 256
        source.connect(analyser)
        const bins = new Uint8Array(analyser.frequencyBinCount)
        const sample = () => {
          if (!recorderRef.current || recorderRef.current.state === 'inactive') return
          analyser.getByteTimeDomainData(bins)
          let sumSq = 0
          for (let i = 0; i < bins.length; i += 1) {
            const norm = (bins[i] - 128) / 128
            sumSq += norm * norm
          }
          const rms = Math.sqrt(sumSq / bins.length)
          setAudioLevel(Math.min(1, rms * 3.2))
          rafRef.current = requestAnimationFrame(sample)
        }
        rafRef.current = requestAnimationFrame(sample)
      } catch {
        // Level meter is cosmetic; ignore Web Audio failures.
      }

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data)
      }

      recorder.onstop = async () => {
        const heldMs = Date.now() - startTimeRef.current
        const wasCancelled = cancelledRef.current
        const actualMime = recorder.mimeType || mimeType || 'audio/webm'
        const blob = new Blob(chunksRef.current, { type: actualMime })
        chunksRef.current = []
        cleanupCapture()

        if (wasCancelled) {
          setVoiceState('idle')
          return
        }
        if (heldMs < MIN_HOLD_MS || blob.size < 512) {
          setVoiceState('idle')
          setNotice('Hold Ctrl + Space while speaking, then release to send.')
          return
        }

        setVoiceState('transcribing')
        try {
          const b64 = await blobToBase64(blob)
          if (!b64) {
            setVoiceState('idle')
            return
          }
          onSendRef.current(b64, actualMime)
        } catch (err) {
          setVoiceState('idle')
          setNotice(err instanceof Error ? err.message : 'Failed to process recorded audio.')
        }
      }

      recorder.start(100)
    } catch (err) {
      holdingRef.current = false
      cleanupCapture()
      setVoiceState('idle')
      setNotice(
        err instanceof Error
          ? `Microphone error: ${err.message}`
          : 'Could not access microphone.',
      )
    }
  }, [cleanupCapture, enabled, stopPlayback, voiceEnabled])

  // Push live state/levels to Electron's centered floating voice HUD when recording/transcribing.
  useEffect(() => {
    window.agent?.notifyOverlay?.({
      state: voiceState,
      level: audioLevel,
      elapsedMs,
    })
  }, [audioLevel, elapsedMs, voiceState])

  // Global Push-to-Talk events from Electron main (globalShortcut + Win32 release watcher).
  useEffect(() => {
    const unsub = window.agent.onEvent((event) => {
      if (event.type === 'ptt_global_status') {
        setGlobalRegistered(Boolean(event.registered))
      } else if (event.type === 'ptt_start') {
        void startRecording()
      } else if (event.type === 'ptt_stop') {
        finishRecording(false)
      } else if (event.type === 'ptt_cancel') {
        finishRecording(true)
      }
    })
    return unsub
  }, [finishRecording, startRecording])

  // Local fallback Push-to-Talk hotkey when globalShortcut is disabled or unavailable.
  useEffect(() => {
    if (!enabled || !voiceEnabled) return
    const useLocalTrigger = !(globalPttEnabled && globalRegistered)

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Escape' && (holdingRef.current || recorderRef.current)) {
        e.preventDefault()
        finishRecording(true)
        return
      }
      if (!useLocalTrigger) return
      if (e.ctrlKey && !e.altKey && !e.metaKey && e.code === 'Space') {
        e.preventDefault()
        if (e.repeat) return
        if (pttMode === 'toggle') {
          if (holdingRef.current || recorderRef.current) finishRecording(false)
          else void startRecording()
        } else {
          void startRecording()
        }
      }
    }

    const onKeyUp = (e: KeyboardEvent) => {
      if (!useLocalTrigger || pttMode !== 'hold') return
      if (!holdingRef.current && !recorderRef.current) return
      if (e.code === 'Space' || e.key === 'Control') {
        finishRecording(false)
      }
    }

    const onBlur = () => {
      if (!useLocalTrigger) return
      if (holdingRef.current || recorderRef.current) {
        finishRecording(false)
      }
    }

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    window.addEventListener('blur', onBlur)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
      window.removeEventListener('blur', onBlur)
    }
  }, [enabled, finishRecording, globalPttEnabled, globalRegistered, pttMode, startRecording, voiceEnabled])

  useEffect(() => {
    return () => {
      cleanupCapture()
      stopPlayback()
    }
  }, [cleanupCapture, stopPlayback])

  return {
    voiceState,
    setVoiceState,
    audioLevel,
    elapsedMs,
    muted,
    setMuted,
    notice,
    setNotice,
    startRecording,
    stopAndSend: () => finishRecording(false),
    cancelRecording: () => finishRecording(true),
    playVoiceReply,
    stopPlayback,
  }
}

function formatDuration(ms: number): string {
  const sec = Math.max(0, Math.floor(ms / 1000))
  const m = Math.floor(sec / 60)
  const s = sec % 60
  return `${m}:${String(s).padStart(2, '0')}`
}

export function VoiceControls({
  ready,
  voiceEnabled,
  voiceState,
  audioLevel,
  elapsedMs,
  muted,
  onToggleMute,
  onPressStart,
  onPressEnd,
  onStopPlayback,
}: {
  ready: boolean
  voiceEnabled: boolean
  voiceState: VoiceState
  audioLevel: number
  elapsedMs: number
  muted: boolean
  onToggleMute: () => void
  onPressStart: () => void
  onPressEnd: () => void
  onStopPlayback: () => void
}) {
  const recording = voiceState === 'recording'
  const transcribing = voiceState === 'transcribing'
  const speaking = voiceState === 'speaking'

  return (
    <div className="flex items-center gap-1.5">
      <Button
        type="button"
        variant={recording ? 'destructive' : 'outline'}
        size="icon"
        disabled={!ready || !voiceEnabled || transcribing}
        onMouseDown={(e) => {
          if (e.button === 0) onPressStart()
        }}
        onMouseUp={onPressEnd}
        onMouseLeave={() => {
          if (recording) onPressEnd()
        }}
        title={
          !voiceEnabled
            ? 'Voice pipeline disabled in Settings'
            : recording
              ? 'Release to send voice instruction'
              : 'Hold Ctrl + Space (or press & hold) to speak'
        }
        aria-label="Push to talk"
        className={recording ? 'animate-pulse' : ''}
      >
        {voiceEnabled ? <Mic className="size-4" /> : <MicOff className="size-4 text-muted-foreground" />}
      </Button>

      {speaking ? (
        <Button
          type="button"
          variant="outline"
          size="icon"
          onClick={onStopPlayback}
          title="Stop speaking"
          aria-label="Stop speaking"
        >
          <Square className="size-3.5 fill-current" />
        </Button>
      ) : (
        <Button
          type="button"
          variant="ghost"
          size="icon"
          disabled={!voiceEnabled}
          onClick={onToggleMute}
          title={muted ? 'Unmute voice replies' : 'Mute voice replies'}
          aria-label={muted ? 'Unmute voice replies' : 'Mute voice replies'}
        >
          {muted ? <VolumeX className="size-4 text-muted-foreground" /> : <Volume2 className="size-4" />}
        </Button>
      )}

      {recording && (
        <div className="hidden items-center gap-1.5 rounded-md border border-destructive/50 bg-destructive/10 px-2 py-1 text-[11px] text-destructive sm:flex">
          <span className="size-2 animate-pulse rounded-full bg-destructive" />
          <span className="tabular-nums font-medium">{formatDuration(elapsedMs)}</span>
          <span className="flex h-3 items-end gap-0.5" aria-hidden="true">
            {[0.25, 0.5, 0.75, 1].map((step) => (
              <span
                key={step}
                className="w-0.5 rounded-full bg-destructive transition-all"
                style={{
                  height: `${Math.max(25, Math.min(100, (audioLevel / step) * 100))}%`,
                }}
              />
            ))}
          </span>
        </div>
      )}
    </div>
  )
}
