import { useEffect, useRef, useState } from 'react'
import { Calendar, Check, Copy, Mic, PanelLeft, PanelRight, Settings, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Textarea } from '@/components/ui/textarea'
import { encodePcm16, mergeDraft, startRecording, type Recording } from '@/lib/voice'
import { DatabaseSetup, SettingsDialog } from '@/components/settings'
import { UserSetup } from '@/components/history'
import { SchedulesDialog } from '@/components/schedules'
import { usePushToTalk, VoiceControls } from '@/components/voice'
import { ChatSidebar } from '@/components/sidebar'
import { AssistantMarkdown } from '@/components/markdown'
import {
  ApprovalPrompt,
  BrowserView,
  LogDialog,
  StatusChip,
  StepList,
  VerificationChip,
  stateLabel,
} from '@/components/runtime'

type DbState = {
  state: 'connecting' | 'connected' | 'unconfigured' | 'error'
  message: string
  config: Partial<DbConfigPublic>
}

type ChatMessage = {
  role: 'user' | 'assistant' | 'error'
  text: string
  thoughts?: string[]
  state?: TaskState
  via?: 'voice'
  verification?: { status: VerificationStatus; details?: string }
}

function Thought({ lines, live = false }: { lines: string[]; live?: boolean }) {
  if (lines.length === 0) return null

  const list = (
    <ul className="mt-1.5 space-y-1 border-l-2 border-border pl-2.5 font-mono text-[11px]">
      {lines.map((line, i) => (
        <li key={i} className="whitespace-pre-wrap text-muted-foreground">
          {line}
        </li>
      ))}
    </ul>
  )

  if (live) {
    return (
      <div className="animate-fade rounded-lg border border-border bg-surface px-3 py-2">
        <span className="label-xs flex items-center gap-2 text-muted-foreground">
          <span className="size-1.5 animate-pulse rounded-full bg-sky-400" />
          Thinking…
        </span>
        {list}
      </div>
    )
  }

  return (
    <details className="group rounded-lg border border-border bg-surface px-3 py-2">
      <summary className="label-xs cursor-pointer select-none text-muted-foreground">
        Thought · {lines.length} steps
      </summary>
      {list}
    </details>
  )
}

// Per-message copy, ChatGPT-style. navigator.clipboard works here because the
// app is a Chromium secure context (file://).
function CopyButton({ text }: { text: string }) {
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle')
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => () => window.clearTimeout(timer.current), [])

  async function copy() {
    try {
      await navigator.clipboard.writeText(text)
      setState('copied')
    } catch {
      setState('failed')
    }
    window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => setState('idle'), 1500)
  }

  const label =
    state === 'copied' ? 'Copied' : state === 'failed' ? 'Copy failed — select the text' : 'Copy message'

  return (
    <button
      type="button"
      onClick={copy}
      aria-label={label}
      title={label}
      className={
        'rounded p-1 text-muted-foreground opacity-0 transition-opacity hover:text-foreground focus-visible:opacity-100 group-hover:opacity-100 ' +
        (state === 'failed' ? 'text-destructive' : '')
      }
    >
      {state === 'copied' ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
    </button>
  )
}

// Splash choreography: index.html owns the markup, App decides when it
// leaves. The splash waits for BOTH the intro video (ended/error) and an
// app-side request (bridge ready / error / safety timeout) — then the splash
// fades out and the chat crossfades in.
let splashDone = false
let splashWanted = false

const SIDEBAR_W = 256
const CHAT_MIN = 416 // px the chat column keeps when the browser pane is open

/** Widest the browser pane may get (%) without squeezing the chat column. */
function maxPaneWidth(sidebarOpen: boolean) {
  const avail = window.innerWidth - (sidebarOpen ? SIDEBAR_W : 0) - 4 - CHAT_MIN
  return Math.max(20, Math.min(70, (avail / window.innerWidth) * 100))
}

function hideSplash() {
  splashWanted = true
  if (!splashDone) return
  const el = document.getElementById('splash')
  if (el && !el.classList.contains('hide')) {
    el.classList.add('hide')
    window.setTimeout(() => el.remove(), 1200)
  }
  document.body.classList.add('chat-visible')
}

function finishSplashVideo() {
  splashDone = true
  if (splashWanted) hideSplash()
}

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [ready, setReady] = useState(false)
  const [liveThoughts, setLiveThoughts] = useState<string[]>([])
  const thoughtsRef = useRef<string[]>([])
  // One-shot: the past transcript is pulled in once per launch, not on every
  // history refresh (the History dialog asks again on purpose).
  const historyAsked = useRef(false)
  const bottomRef = useRef<HTMLDivElement>(null)
  // Until PostgreSQL is reachable the app stays behind the setup dialog.
  const [db, setDb] = useState<DbState>({ state: 'connecting', message: '', config: {} })
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [user, setUser] = useState<AtlasUser | null>(null)
  const [userPicking, setUserPicking] = useState(false)
  const [userMessage, setUserMessage] = useState('')
  const [sidebarOpen, setSidebarOpen] = useState(true)
  // Browser pane: collapsible like the sidebar, and the splitter width sticks
  // between launches. Clamp on read so a bad stored value can't hide the pane.
  const [browserOpen, setBrowserOpen] = useState(
    () => localStorage.getItem('atlas:browser-open') !== '0',
  )
  const [browserWidth, setBrowserWidth] = useState(() => {
    const saved = Number(localStorage.getItem('atlas:browser-width'))
    const w = saved >= 20 && saved <= 70 ? saved : 38
    return Math.min(w, maxPaneWidth(true))
  })
  const [schedulesOpen, setSchedulesOpen] = useState(false)
  // Task state, live browser view, steps, approvals, logs.
  const [taskState, setTaskState] = useState<TaskState>('idle')
  const [taskNote, setTaskNote] = useState('')
  // Live frames bypass React: they are written straight onto the <img> in
  // BrowserView. `frame` was React state, so each of the ~20 frames/second
  // re-rendered the entire transcript. `hasFrame` flips once, to retire the
  // placeholder — re-setting the same value does not re-render.
  const frameRef = useRef<HTMLImageElement>(null)
  const [hasFrame, setHasFrame] = useState(false)
  const [frameUrl, setFrameUrl] = useState('')
  const [steps, setSteps] = useState<string[]>([])
  const [approval, setApproval] = useState<{
    id: string
    action: string
    detail: string
    risk?: string
    scope?: string
    explanation?: string
  } | null>(null)
  const [logs, setLogs] = useState<LogRow[]>([])
  const [logTask, setLogTask] = useState<number | null>(null)
  const [logOpen, setLogOpen] = useState(false)
  const [env, setEnv] = useState({ env: 'playwright', headless: false, windowsAutomation: false })
  const [currentChatId, setCurrentChatId] = useState<number | null>(null)
  const [voiceEnabled, setVoiceEnabled] = useState(true)
  const [pttMode, setPttMode] = useState<'hold' | 'toggle'>('hold')
  const [globalPttEnabled, setGlobalPttEnabled] = useState(true)
  const [modelSwitchNotice, setModelSwitchNotice] = useState<{
    role: string
    from_model: string
    to_model: string
    reason: string
  } | null>(null)

  const chatActive =
    ready &&
    db.state === 'connected' &&
    Boolean(user) &&
    !userPicking &&
    !settingsOpen &&
    !schedulesOpen &&
    !logOpen &&
    approval === null

  const voice = usePushToTalk({
    enabled: chatActive,
    voiceEnabled,
    pttMode,
    globalPttEnabled,
    onSendAudio: (audioB64, mimeType) => {
      window.agent.send({ type: 'voice_audio', audio_b64: audioB64, mime_type: mimeType })
    },
  })
  const voiceRef = useRef(voice)
  useEffect(() => {
    voiceRef.current = voice
  }, [voice])

  // Voice composer: record, then either edit the transcript or send it.
  const [voicePhase, setVoicePhase] = useState<'idle' | 'recording' | 'transcribing'>('idle')
  const [voiceSeconds, setVoiceSeconds] = useState(0)
  const recorderRef = useRef<Recording | null>(null)
  const voiceStarted = useRef(0)
  const voiceMode = useRef<'edit' | 'send'>('edit')
  const voiceRequest = useRef(0)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  // The onEvent subscription is mounted once; read live values through refs.
  const readyRef = useRef(ready)
  const busyRef = useRef(busy)
  readyRef.current = ready
  busyRef.current = busy

  // Drains accumulated activity into a finished block for the next reply.
  function takeThoughts(): string[] | undefined {
    const taken = thoughtsRef.current.length > 0 ? [...thoughtsRef.current] : undefined
    thoughtsRef.current = []
    setLiveThoughts([])
    return taken
  }

  // Load a specific chat into the view. The backend replays its turns and
  // returns the whole transcript, so the next message continues that chat.
  function loadTaskConversation(row: HistoryRow) {
    takeThoughts()
    setMessages([])
    setSteps([])
    setTaskState('idle')
    setTaskNote('')
    setInput('')
    setCurrentChatId(row.chat_id)
    window.agent.send({ type: 'chat_load', chat_id: row.chat_id })
  }

  useEffect(() => {
    const unsubscribe = window.agent.onEvent((event) => {
      if (event.type === 'ready') {
        setReady(true)
        hideSplash()
      } else if (event.type === 'busy') setBusy(event.value)
      else if (event.type === 'activity') {
        thoughtsRef.current.push(event.text)
        setLiveThoughts([...thoughtsRef.current])
      } else if (event.type === 'reply')
        setMessages((m) => [
          ...m,
          { role: 'assistant', text: event.text, thoughts: takeThoughts() },
        ])
      else if (event.type === 'error') {
        hideSplash()
        setMessages((m) => [...m, { role: 'error', text: event.text, thoughts: takeThoughts() }])
      } else if (event.type === 'verification') {
        setMessages((m) =>
          m.map((last, i) =>
            i === m.length - 1 && last.role === 'assistant'
              ? {
                  ...last,
                  verification: { status: event.status, details: event.details },
                }
              : last,
          ),
        )
      } else if (event.type === 'task_status') {
        setTaskState(event.state)
        setTaskNote(event.text)
        if (event.chat_id) setCurrentChatId(event.chat_id)
        if (event.state === 'planned') setSteps([])
        if (event.state === 'step') setSteps((s) => [...s.slice(-19), event.text])
        if (
          event.state === 'completed' ||
          event.state === 'failed' ||
          event.state === 'stopped' ||
          event.state === 'interrupted'
        )
          setMessages((m) =>
            m.length === 0
              ? m
              : m.map((last, i) =>
                  i === m.length - 1 && last.role !== 'user'
                    ? { ...last, state: event.state }
                    : last,
                ),
          )
      } else if (event.type === 'screenshot') {
        const img = frameRef.current
        if (img) img.src = `data:image/png;base64,${event.image}`
        setHasFrame(true)
        // Screencast frames carry no URL — keep the last known one.
        if (event.url) setFrameUrl(event.url)
      } else if (event.type === 'approval_request')
        setApproval({
          id: event.id,
          action: event.action,
          detail: event.detail,
          risk: event.risk,
          scope: event.scope,
          explanation: event.explanation,
        })
      else if (event.type === 'approval_resolved') {
        setApproval((a) => (a?.id === event.id ? null : a))
      } else if (event.type === 'logs') setLogs(event.rows)
      else if (event.type === 'settings') {
        const s = event.settings as Record<string, unknown>
        setEnv({
          env: String(s.env ?? 'playwright'),
          headless: Boolean(s.headless),
          windowsAutomation: Boolean(s.windows_automation_enabled ?? true),
        })
      } else if (event.type === 'model_switched') {
        setModelSwitchNotice({
          role: event.role,
          from_model: event.from_model,
          to_model: event.to_model,
          reason: event.reason,
        })
      } else if (event.type === 'voice_settings') {
        const cfg = event.config as Record<string, unknown>
        if (typeof cfg.voice_enabled === 'boolean') setVoiceEnabled(cfg.voice_enabled)
        if (cfg.ptt_mode === 'hold' || cfg.ptt_mode === 'toggle') setPttMode(cfg.ptt_mode)
        if (typeof cfg.global_ptt_enabled === 'boolean') setGlobalPttEnabled(cfg.global_ptt_enabled)
      } else if (event.type === 'voice_state') {
        voiceRef.current.setVoiceState((prev) =>
          event.state === 'idle' && prev === 'speaking' ? prev : event.state,
        )
      } else if (event.type === 'voice_transcript') {
        if (event.empty || !event.text.trim()) {
          voiceRef.current.setVoiceState('idle')
          voiceRef.current.setNotice('No speech detected. Hold Ctrl + Space while speaking.')
        } else {
          voiceRef.current.setNotice(null)
          setMessages((m) => [...m, { role: 'user', text: event.text, via: 'voice' }])
          if (!event.as_note) {
            setSteps([])
            setTaskState('running')
            setTaskNote(event.text)
          }
        }
      } else if (event.type === 'voice_reply') {
        voiceRef.current.playVoiceReply({
          text: event.text,
          audio_b64: event.audio_b64,
          mime_type: event.mime_type,
          provider: event.provider,
          use_browser_tts: event.use_browser_tts,
        })
      } else if (event.type === 'voice_result') {
        setVoicePhase('idle')
        const text = event.text.trim()
        if (!text) {
          setMessages((m) => [
            ...m,
            { role: 'error', text: 'No speech detected — try again.', thoughts: takeThoughts() },
          ])
          return
        }
        if (voiceMode.current === 'send') sendText(text)
        else {
          setInput((current) => mergeDraft(current, text))
          window.setTimeout(() => inputRef.current?.focus(), 0)
        }
      } else if (event.type === 'voice_error') {
        if (event.request_id !== undefined) {
          setVoicePhase('idle')
          setMessages((m) => [
            ...m,
            { role: 'error', text: event.text, thoughts: takeThoughts() },
          ])
        } else {
          voiceRef.current.setVoiceState('idle')
          voiceRef.current.setNotice(event.text)
        }
      } else if (event.type === 'history') {
        // History is only used by the sidebar now, not auto-loaded
      } else if (event.type === 'chat_loaded') {
        const rows: ChatMessage[] = []
        for (const row of event.rows) {
          rows.push({ role: 'user', text: row.description })
          rows.push({
            role: row.status === 'failed' ? 'error' : 'assistant',
            text: row.summary || '(no result recorded)',
            state: row.status as TaskState,
            verification: row.verification_status
              ? { status: row.verification_status }
              : undefined,
          })
        }
        setMessages(rows)
        setSteps([])
        setTaskState('idle')
        setTaskNote('')
      } else if (event.type === 'db_status') {
        setDb({ state: event.state, message: event.message, config: event.config })
        if (event.state === 'connected') window.agent.send({ type: 'user_get' })
      } else if (event.type === 'user') {
        setUser(event.user)
        setUserMessage(event.error ?? '')
        if (event.user) {
          setUserPicking(false)
          newChat()
        }
      }
    })
    // The bridge emits "ready" at startup — it may have raced ahead of this
    // subscription, so ask again now that we're listening. Same for the
    // database status, which is also reported at startup.
    window.agent.send({ type: 'status' })
    window.agent.send({ type: 'db_config' })
    window.agent.send({ type: 'settings_get' })
    window.agent.send({ type: 'voice_settings_get' })

    // Splash exit: wait for the intro video. The dead-man switch is armed
    // from ACTUAL playback start (the clip can begin seconds after mount) so
    // it can never cut the video off; 30s absolute cap until armed.
    const forceSplashDone = () => {
      splashDone = true
      hideSplash()
    }
    let splashTimer = window.setTimeout(forceSplashDone, 30000)
    const video = document.querySelector<HTMLVideoElement>('#splash video')
    if (video) {
      video.addEventListener('ended', finishSplashVideo, { once: true })
      video.addEventListener('error', finishSplashVideo, { once: true })
      if (video.ended || video.error) finishSplashVideo()
      const armDeadMan = () => {
        const d = video.duration
        if (!isFinite(d) || d <= 0) return
        window.clearTimeout(splashTimer)
        splashTimer = window.setTimeout(forceSplashDone, d * 1000 + 2000)
      }
      if (isFinite(video.duration)) armDeadMan()
      else video.addEventListener('loadedmetadata', armDeadMan, { once: true })
      video.addEventListener('playing', armDeadMan, { once: true })
    } else {
      finishSplashVideo()
    }

    return () => {
      unsubscribe()
      window.clearTimeout(splashTimer)
    }
  }, [])

  useEffect(() => {
    // Don't auto-load history - each chat is isolated like ChatGPT
  }, [user?.user_id])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, liveThoughts])

  useEffect(() => {
    if (voicePhase !== 'recording') return
    const timer = window.setInterval(
      () => setVoiceSeconds((performance.now() - voiceStarted.current) / 1000),
      200,
    )
    return () => window.clearInterval(timer)
  }, [voicePhase])

  useEffect(() => {
    localStorage.setItem('atlas:browser-open', browserOpen ? '1' : '0')
  }, [browserOpen])

  useEffect(() => {
    localStorage.setItem('atlas:browser-width', String(Math.round(browserWidth)))
  }, [browserWidth])

  // The pane is a percentage of the window, so a stored or dragged width can
  // leave the chat column too narrow for the header. Re-fit on resize and on
  // sidebar toggles; it only ever shrinks, so the chosen width is kept.
  useEffect(() => {
    const fit = () => setBrowserWidth((w) => Math.min(w, maxPaneWidth(sidebarOpen)))
    fit()
    window.addEventListener('resize', fit)
    return () => window.removeEventListener('resize', fit)
  }, [sidebarOpen])

  // Splitter drag: the pane is anchored to the right edge, so its width is
  // simply the distance from the pointer to that edge, in percent.
  function startResize() {
    const move = (ev: PointerEvent) => {
      const pct = ((window.innerWidth - ev.clientX) / window.innerWidth) * 100
      setBrowserWidth(Math.min(maxPaneWidth(sidebarOpen), Math.max(20, pct)))
    }
    const stop = () => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', stop)
      document.body.style.cursor = ''
      document.body.style.userSelect = ''
    }
    document.body.style.cursor = 'col-resize'
    document.body.style.userSelect = 'none'
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', stop)
  }

  function sendText(text: string) {
    const message = text.trim()
    if (!message || !readyRef.current) return
    voice.stopPlayback()
    voice.setNotice(null)
    setMessages((m) => [...m, { role: 'user', text: message }])
    if (!busyRef.current) {
      setSteps([])
      setTaskState('running')
      setTaskNote(message)
    }
    // While a task runs, messages are injected into it instead of queued.
    window.agent.send({ type: busyRef.current ? 'note' : 'chat', text: message })
    setInput('')
  }

  function send() {
    sendText(input)
  }

  async function startVoice() {
    if (voicePhase !== 'idle' || !readyRef.current) return
    try {
      recorderRef.current = await startRecording()
      voiceStarted.current = performance.now()
      setVoiceSeconds(0)
      setVoicePhase('recording')
    } catch {
      setMessages((m) => [
        ...m,
        {
          role: 'error',
          text: 'Microphone unavailable. Allow microphone access for ATLAS in Windows privacy settings.',
          thoughts: takeThoughts(),
        },
      ])
    }
  }

  function cancelVoice() {
    recorderRef.current?.cancel()
    recorderRef.current = null
    setVoicePhase('idle')
  }

  // Stop → editable transcript; Send → transcript goes straight out.
  async function finishVoice(mode: 'edit' | 'send') {
    const recording = recorderRef.current
    if (!recording) return
    recorderRef.current = null
    setVoicePhase('transcribing')
    try {
      const audio = await encodePcm16(await recording.stop())
      voiceMode.current = mode
      window.agent.send({
        type: 'voice_transcribe',
        audio,
        request_id: ++voiceRequest.current,
      })
    } catch {
      setVoicePhase('idle')
      setMessages((m) => [
        ...m,
        {
          role: 'error',
          text: 'Could not process the recording. Try again.',
          thoughts: takeThoughts(),
        },
      ])
    }
  }

  function stopTask() {
    voice.stopPlayback()
    window.agent.send({ type: 'stop' })
  }

  function newChat() {
    voice.stopPlayback()
    voice.setNotice(null)
    takeThoughts()
    setMessages([])
    setSteps([])
    setTaskState('idle')
    setTaskNote('')
    setInput('')
    setCurrentChatId(null)
    historyAsked.current = false
    // The bridge stops any running task first, then starts a fresh session.
    window.agent.send({ type: 'reset' })
  }

  // Normal use is blocked until the database is configured and reachable.
  if (db.state === 'connecting') {
    return (
      <div className="flex h-screen items-center justify-center bg-background text-sm text-muted-foreground">
        Connecting to the database…
      </div>
    )
  }

  if (db.state !== 'connected') {
    return <DatabaseSetup initial={db.config} message={db.message} />
  }

  // No user picked yet, or the user asked to switch — ask who is running this.
  if (!user || userPicking) {
    return (
      <UserSetup
        selected={userPicking ? user : null}
        message={userMessage}
        onSwitch={() => {
          setUserPicking(false)
          window.agent.send({ type: 'user_get' })
        }}
      />
    )
  }

  return (
    <div className="flex h-screen overflow-hidden bg-background text-foreground">
      {sidebarOpen && (
        <ChatSidebar
          userId={user?.user_id || null}
          activeChatId={currentChatId}
          onNewChat={newChat}
          onSelectChat={loadTaskConversation}
          onOpenLog={(row) => {
            setLogs([])
            setLogTask(row.task_id)
            setLogOpen(true)
          }}
          onDeleteChat={(row) => {
            if (!window.confirm(`Delete "${row.description || 'this chat'}"?`)) return
            window.agent.send({ type: 'chat_delete', chat_id: row.chat_id })
            if (row.chat_id === currentChatId) newChat()
          }}
          footer={
            <div className="flex flex-col gap-2 border-t border-border bg-background/60 p-2.5">
              <div className="flex items-center justify-between px-1">
                <div className="flex min-w-0 items-center gap-1.5">
                  <span className="size-2 shrink-0 rounded-full bg-emerald-400" />
                  <span className="label-xs truncate text-muted-foreground">
                    {db.config.host || 'local'}
                    {db.config.port ? `:${db.config.port}` : ''}
                  </span>
                </div>
                <span className="label-xs shrink-0 text-muted-foreground">OK</span>
              </div>
              <div className="flex items-center gap-1">
                <span className="label-xs rounded-full border border-border bg-surface px-2 py-0.5 text-primary">
                  BROWSER
                </span>
                <span className="label-xs rounded-full border border-border bg-surface px-2 py-0.5 text-emerald-300">
                  OS
                </span>
                <span className="label-xs rounded-full border border-border bg-surface px-2 py-0.5 text-amber-300">
                  DESKTOP
                </span>
              </div>
            </div>
          }
        />
      )}
      {/* min-h-0: without it the flex child grows past h-screen and the whole
          window scrolls instead of the transcript. */}
      <div className="flex min-h-0 min-w-0 flex-1 flex-col @container">
        <header className="flex h-14 shrink-0 items-center gap-2 overflow-hidden border-b border-border bg-sidebar px-2.5">
          <div className="flex shrink-0 items-center gap-2 border-border pr-2.5 @[42rem]:border-r">
            <Button
              variant="outline"
              size="icon-sm"
              onClick={() => setSidebarOpen((o) => !o)}
              title={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
              aria-label={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
            >
              <PanelLeft />
            </Button>
            <h1 className="font-mono text-[13px] font-semibold tracking-wider uppercase">
              Atlas
            </h1>
            <div
              className="hidden items-center gap-1.5 rounded-full border border-border bg-background px-2 py-0.5 @[60rem]:flex"
              title={`Browser environment: ${env.env}`}
            >
              <span className="size-2 shrink-0 rounded-full bg-emerald-400" />
              <span className="label-xs text-muted-foreground uppercase">
                local · {env.env}
                {env.headless ? ' · headless' : ''}
                {env.windowsAutomation ? ' · WinAuto' : ''}
              </span>
            </div>
          </div>

          <div className="hidden min-w-0 flex-1 justify-center @[45rem]:flex">
            <div className="flex min-w-0 max-w-full items-center gap-2 rounded-full border border-border bg-surface px-3 py-1">
              <span
                className={`size-1.5 shrink-0 rounded-full ${
                  !ready
                    ? 'bg-muted-foreground'
                    : busy
                      ? 'animate-pulse bg-sky-400'
                      : 'bg-emerald-400'
                }`}
              />
              <span className="label-xs shrink-0 font-semibold tracking-wide text-foreground uppercase">
                {!ready ? 'Connecting' : `Operational / ${stateLabel(taskState)}`}
              </span>
              <span className="shrink-0 text-[10px] text-border">|</span>
              <span className="label-xs min-w-0 truncate text-muted-foreground">
                {busy && taskNote ? taskNote : 'Host daemon ready'}
              </span>
            </div>
          </div>

          <div className="ml-auto flex shrink-0 items-center gap-1.5">
            <Button
              variant="outline"
              size="sm"
              className="px-2 @[34rem]:px-3"
              onClick={() => setSchedulesOpen(true)}
              title="Tasks that run on their own"
              aria-label="Schedules"
            >
              <Calendar className="@[34rem]:hidden" />
              <span className="hidden @[34rem]:inline">Schedules</span>
            </Button>
            <Button
              variant="outline"
              size="sm"
              className="px-2 @[34rem]:px-3"
              onClick={() => setSettingsOpen(true)}
              title="Runtime configuration"
              aria-label="Settings"
            >
              <Settings className="@[34rem]:hidden" />
              <span className="hidden @[34rem]:inline">Settings</span>
            </Button>
            <Button
              variant="outline"
              size="icon-sm"
              onClick={() => setBrowserOpen((o) => !o)}
              title={browserOpen ? 'Hide browser view' : 'Show browser view'}
              aria-label={browserOpen ? 'Hide browser view' : 'Show browser view'}
            >
              <PanelRight />
            </Button>
            <Button
              variant="outline"
              size="icon-sm"
              onClick={() => setUserPicking(true)}
              title={`Signed in as ${user.name} — switch user`}
              aria-label={`Signed in as ${user.name} — switch user`}
            >
              <span className="grid size-5 place-items-center rounded-full bg-primary font-mono text-[10px] font-bold text-primary-foreground">
                {user.name.trim().slice(0, 1).toUpperCase() || '?'}
              </span>
            </Button>
          </div>
        </header>

        <ScrollArea className="min-h-0 flex-1">
          <div className="mx-auto flex w-full max-w-2xl flex-col gap-3 px-4 py-4">
            {messages.length === 0 && liveThoughts.length === 0 && (
              <section className="animate-fade mt-4 flex flex-col gap-3">
                <div className="rounded-xl border border-border bg-surface p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-surface-high">
                        <span className="size-2 rounded-full bg-primary" />
                      </span>
                      <div className="flex flex-col">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-[15px] font-semibold">ATLAS Core Online</span>
                          <span className="label-xs inline-flex items-center gap-1 rounded-full bg-emerald-400/10 px-1.5 py-0.5 text-emerald-300">
                            <span className="size-1.5 animate-ping rounded-full bg-emerald-400" />
                            LIVE
                          </span>
                        </div>
                        <p className="text-xs text-muted-foreground">
                          Autonomous computer operator standing by. You approve anything risky
                          before it runs.
                        </p>
                      </div>
                    </div>
                    <div className="label-xs flex items-center gap-1.5 rounded-full bg-surface-low px-2.5 py-1">
                      <span className="text-amber-400">SUPERVISED</span>
                      <span className="text-border">•</span>
                      <span className="text-emerald-300">GATE ACTIVE</span>
                    </div>
                  </div>

                  <dl className="mt-3 grid grid-cols-2 gap-3 rounded-lg bg-background/50 p-3 @[36rem]:grid-cols-4">
                    <div className="flex flex-col gap-0.5">
                      <dt className="label-caps">Environment</dt>
                      <dd className="label-xs text-foreground">
                        {env.env}
                        {env.headless ? ' · headless' : ''}
                      </dd>
                    </div>
                    <div className="flex flex-col gap-0.5">
                      <dt className="label-caps">Execution guard</dt>
                      <dd className="label-xs text-emerald-300">Level-2 strict</dd>
                    </div>
                    <div className="flex flex-col gap-0.5">
                      <dt className="label-caps">Specialists</dt>
                      <dd className="label-xs text-foreground">3 / 3 connected</dd>
                    </div>
                    <div className="flex flex-col gap-0.5">
                      <dt className="label-caps">Database</dt>
                      <dd className="label-xs truncate text-primary">
                        {db.config.host || 'local'}
                        {db.config.port ? `:${db.config.port}` : ''}
                      </dd>
                    </div>
                  </dl>
                </div>

                <div className="flex flex-col gap-1">
                  <div className="flex items-center justify-between px-1">
                    <span className="label-caps">Specialist daemon matrix</span>
                    <span className="label-xs text-muted-foreground">3 / 3 CONNECTED</span>
                  </div>
                  <div className="grid grid-cols-1 gap-2 @[36rem]:grid-cols-3">
                    {[
                      {
                        name: 'Browser',
                        spec: 'Chromium',
                        body: 'DOM extraction, web automation, authenticated sessions and form work.',
                        caps: 'DOM · OCR · cookies',
                      },
                      {
                        name: 'Machine',
                        spec: 'Shell',
                        body: 'Local subshell: filesystem operations, database queries, network checks.',
                        caps: 'Shell · files · DB',
                      },
                      {
                        name: 'Desktop',
                        spec: 'Input',
                        body: 'Mouse and keyboard on the host when a task needs a real window.',
                        caps: 'Mouse · keys · windows',
                      },
                    ].map((s) => (
                      <div
                        key={s.name}
                        className="flex flex-col gap-1 rounded-lg border border-border bg-surface p-3"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="label-xs font-semibold text-foreground">
                            {s.name} specialist
                          </span>
                          <span className="label-xs text-muted-foreground">{s.spec}</span>
                        </div>
                        <p className="text-xs text-muted-foreground">{s.body}</p>
                        <span className="label-xs mt-auto pt-1 text-primary">{s.caps}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </section>
            )}
            {messages.map((m, i) => (
              <div
                key={i}
                className={
                  m.role === 'user'
                    ? 'animate-rise group min-w-0 max-w-[85%] self-end'
                    : 'animate-rise group flex min-w-0 max-w-[90%] flex-col gap-1.5 self-start'
                }
              >
                {m.thoughts && m.thoughts.length > 0 && <Thought lines={m.thoughts} />}
                {m.role === 'user' && (
                  <span className="label-caps mb-1 text-right">Operator directive</span>
                )}
                <div
                  className={
                    m.role === 'user'
                      ? 'break-words rounded-lg border border-primary/25 bg-primary/10 px-3 py-2 text-sm text-foreground'
                      : m.role === 'error'
                        ? 'break-words rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm whitespace-pre-wrap text-destructive'
                        : 'break-words rounded-lg border border-border bg-card px-3 py-2 text-sm'
                  }
                >
                  {m.via === 'voice' && (
                    <span className="mb-1 flex items-center gap-1 text-[10px] opacity-80">
                      <Mic className="size-3" /> Voice
                    </span>
                  )}
                  {m.role === 'assistant' ? <AssistantMarkdown text={m.text} /> : m.text}
                </div>
                {m.state && m.state !== 'idle' && (
                  <StatusChip state={m.state} />
                )}
                {m.verification && (
                  <VerificationChip
                    status={m.verification.status}
                    details={m.verification.details}
                  />
                )}
                <div className={m.role === 'user' ? 'flex justify-end' : 'flex'}>
                  <CopyButton text={m.text} />
                </div>
              </div>
            ))}
            {liveThoughts.length > 0 && <Thought lines={liveThoughts} live />}
            <div className="flex flex-col gap-2">
              <StepList steps={steps} />
              {busy && (
                <StatusChip
                  state={taskState}
                  text={taskState === 'running' ? taskNote : undefined}
                />
              )}
            </div>
            <div ref={bottomRef} />
          </div>
        </ScrollArea>

        <footer className="shrink-0 border-t border-border bg-sidebar/60 px-3 py-2.5">
          {voice.notice && (
            <div className="mx-auto mb-2 flex max-w-2xl items-center justify-between gap-2 rounded-md border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-300">
              <span>{voice.notice}</span>
              <div className="flex shrink-0 items-center gap-2">
                <button
                  type="button"
                  className="underline hover:text-amber-100"
                  onClick={() => setSettingsOpen(true)}
                >
                  Voice settings
                </button>
                <button
                  type="button"
                  className="text-muted-foreground hover:text-foreground"
                  onClick={() => voice.setNotice(null)}
                >
                  Dismiss
                </button>
              </div>
            </div>
          )}
          <div className="mx-auto flex w-full max-w-2xl items-end gap-2 rounded-lg border border-border bg-surface p-1.5 transition-colors focus-within:border-outline">
            <Textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  send()
                }
              }}
              placeholder={
                voice.voiceState === 'recording'
                  ? 'Listening… release Ctrl + Space to execute…'
                  : voice.voiceState === 'transcribing'
                    ? 'Transcribing speech…'
                    : busy
                      ? 'Task running — Enter sends a note or hold Ctrl + Space…'
                      : 'Ask ATLAS via text or hold Ctrl + Space to speak…'
              }
              rows={2}
              className="field-sizing-fixed min-h-0 min-w-0 flex-1 resize-none border-0 bg-transparent px-1.5 py-1 shadow-none focus-visible:ring-0"
            />
            <VoiceControls
              ready={ready}
              voiceEnabled={voiceEnabled}
              voiceState={voice.voiceState}
              audioLevel={voice.audioLevel}
              elapsedMs={voice.elapsedMs}
              muted={voice.muted}
              onToggleMute={() => voice.setMuted((v) => !v)}
              onPressStart={() => void voice.startRecording()}
              onPressEnd={voice.stopAndSend}
              onStopPlayback={voice.stopPlayback}
            />
            {voicePhase === 'recording' && (
              <span className="label-xs flex items-center gap-1.5 self-center px-1 tabular-nums text-destructive">
                <span className="size-1.5 animate-pulse rounded-full bg-destructive" />
                {voiceSeconds.toFixed(1)}s
              </span>
            )}
            {voicePhase === 'transcribing' && (
              <span className="label-xs self-center px-1 text-muted-foreground">
                Transcribing…
              </span>
            )}
            <Button
              variant="ghost"
              size="icon"
              className={voicePhase === 'recording' ? 'text-destructive' : ''}
              onClick={voicePhase === 'recording' ? cancelVoice : startVoice}
              disabled={
                voicePhase === 'transcribing' || (voicePhase === 'idle' && !ready)
              }
              title={voicePhase === 'recording' ? 'Discard recording' : 'Record a voice message'}
              aria-label={
                voicePhase === 'recording' ? 'Discard recording' : 'Record a voice message'
              }
            >
              {voicePhase === 'recording' ? <X /> : <Mic />}
            </Button>
            {busy && voicePhase === 'idle' && (
              <Button
                variant="outline"
                className="animate-fade"
                onClick={stopTask}
                title="Stop the current task"
              >
                Stop
              </Button>
            )}
            {voicePhase === 'recording' && (
              <Button
                variant="outline"
                onClick={() => finishVoice('edit')}
                title="Stop and put the transcript in the message box"
              >
                Stop
              </Button>
            )}
            <Button
              onClick={voicePhase === 'recording' ? () => finishVoice('send') : () => send()}
              disabled={
                voicePhase === 'transcribing' ||
                (voicePhase === 'idle' && (!ready || !input.trim()))
              }
            >
              Send
            </Button>
          </div>
          <p className="label-xs mx-auto mt-1.5 flex max-w-2xl flex-wrap items-center gap-1.5 text-muted-foreground">
            <kbd className="rounded border border-border bg-surface-high px-1 py-0.5 text-[10px]">
              Enter
            </kbd>
            send
            <kbd className="rounded border border-border bg-surface-high px-1 py-0.5 text-[10px]">
              Shift+Enter
            </kbd>
            newline
            <span className="text-muted-foreground">
              {voice.voiceState === 'recording'
                ? '· Recording (release Ctrl + Space to run, Esc to cancel)'
                : voice.voiceState === 'transcribing'
                  ? '· Transcribing voice instruction…'
                  : voice.voiceState === 'speaking'
                    ? '· Speaking reply (hold Ctrl + Space to interrupt)'
                    : '· Hold Ctrl + Space to speak'}
            </span>
            <span className="ml-auto hidden sm:inline">
              {busy ? 'approval gate armed' : 'supervised mode'}
            </span>
          </p>
        </footer>
      </div>

      {browserOpen && (
        <>
          <div
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize browser view"
            tabIndex={0}
            onPointerDown={startResize}
            onKeyDown={(e) => {
              if (e.key === 'ArrowLeft')
                setBrowserWidth((w) => Math.min(maxPaneWidth(sidebarOpen), w + 2))
              if (e.key === 'ArrowRight') setBrowserWidth((w) => Math.max(20, w - 2))
            }}
            className="hidden w-1 shrink-0 cursor-col-resize bg-border hover:bg-primary/60 lg:block"
          />
          <BrowserView
            imgRef={frameRef}
            hasFrame={hasFrame}
            url={frameUrl}
            width={browserWidth}
          />
        </>
      )}

      {modelSwitchNotice && (
        <aside
          role="status"
          className="fixed right-4 top-16 z-40 w-80 rounded-lg border border-amber-500/50 bg-background/95 p-3.5 text-xs shadow-xl backdrop-blur"
        >
          <p className="font-semibold text-amber-400">Model switched due to rate limits</p>
          <p className="mt-1 text-muted-foreground">
            {modelSwitchNotice.role === 'executor' ? 'Browser-Executor' : 'Planner'} switched from{' '}
            <span className="font-mono text-foreground">{modelSwitchNotice.from_model}</span> to{' '}
            <span className="font-mono text-foreground">{modelSwitchNotice.to_model}</span>.
          </p>
          <p className="mt-1.5 text-[11px] text-muted-foreground">
            You can continue with this free OpenRouter model or switch the{' '}
            {modelSwitchNotice.role === 'executor' ? 'Executor' : 'Planner'} to a local Ollama model.
          </p>
          <div className="mt-2.5 flex items-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              className="h-7 px-2.5 text-xs"
              onClick={() => {
                setSettingsOpen(true)
                setModelSwitchNotice(null)
              }}
            >
              Switch to local model
            </Button>
            <Button
              size="sm"
              variant="ghost"
              className="h-7 px-2 text-xs"
              onClick={() => setModelSwitchNotice(null)}
            >
              Dismiss
            </Button>
          </div>
        </aside>
      )}

      <SettingsDialog open={settingsOpen} onOpenChange={setSettingsOpen} db={db} />
      <SchedulesDialog open={schedulesOpen} onOpenChange={setSchedulesOpen} />
      <LogDialog
        taskId={logTask}
        rows={logs}
        open={logOpen}
        onOpenChange={setLogOpen}
      />
      <ApprovalPrompt
        request={approval}
        onAnswer={(id, decision) =>
          window.agent.send({ type: 'approval_response', id, decision })
        }
      />
    </div>
  )
}
