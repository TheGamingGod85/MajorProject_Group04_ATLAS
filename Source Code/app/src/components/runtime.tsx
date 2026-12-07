import { useEffect, useState, type RefObject } from 'react'
import { Dialog as DialogPrimitive } from 'radix-ui'
import { Button } from '@/components/ui/button'

const STATE_TONE: Record<TaskState, string> = {
  idle: 'border-border bg-surface text-muted-foreground',
  running: 'border-sky-400/20 bg-sky-400/10 text-sky-300',
  planned: 'border-sky-400/20 bg-sky-400/10 text-sky-300',
  step: 'border-sky-400/20 bg-sky-400/10 text-sky-300',
  denied: 'border-amber-400/20 bg-amber-400/10 text-amber-300',
  needs_input: 'border-amber-400/20 bg-amber-400/10 text-amber-300',
  completed: 'border-emerald-400/20 bg-emerald-400/10 text-emerald-300',
  failed: 'border-destructive/30 bg-destructive/10 text-destructive',
  stopped: 'border-amber-400/20 bg-amber-400/10 text-amber-300',
  interrupted: 'border-amber-400/20 bg-amber-400/10 text-amber-300',
}

export function stateLabel(state: TaskState): string {
  return STATE_LABEL[state]
}

const STATE_LABEL: Record<TaskState, string> = {
  idle: 'idle',
  running: 'running',
  planned: 'planned',
  step: 'working',
  denied: 'denied',
  needs_input: 'needs input',
  completed: 'done',
  failed: 'failed',
  stopped: 'stopped',
  interrupted: 'interrupted',
}

/** Row 8/15 — per-task state, not a global "working…" badge. */
export function StatusChip({ state, text }: { state: TaskState; text?: string }) {
  const working = state === 'running' || state === 'planned' || state === 'step'
  return (
    <span
      className={`inline-flex max-w-full items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] transition-colors duration-200 ${STATE_TONE[state]}`}
    >
      <span
        className={`size-1.5 shrink-0 rounded-full bg-current ${working ? 'animate-pulse' : ''}`}
      />
      <span className="tracking-wide uppercase">{STATE_LABEL[state]}</span>
      {text && <span className="truncate font-sans opacity-70">{text}</span>}
    </span>
  )
}

const VERIFICATION_TONE: Record<VerificationStatus, string> = {
  verified: 'border-emerald-400/20 bg-emerald-400/10 text-emerald-300',
  failed: 'border-destructive/30 bg-destructive/10 text-destructive',
  inconclusive: 'border-border bg-surface text-muted-foreground',
}

const VERIFICATION_LABEL: Record<VerificationStatus, string> = {
  verified: 'verified',
  failed: 'verification failed',
  inconclusive: 'unverified',
}

/** Independent outcome of the last action — never the executor's own claim. */
export function VerificationChip({
  status,
  details,
}: {
  status: VerificationStatus
  details?: string
}) {
  return (
    <span
      title={details}
      className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] tracking-wide uppercase ${VERIFICATION_TONE[status]}`}
    >
      {VERIFICATION_LABEL[status]}
    </span>
  )
}

/** Row 10 — the browser as the agent sees it, next to the chat.
 *
 *  The <img> is driven imperatively through `imgRef`, not from React state.
 *  A screencast frame arrives ~20x/second, and holding that in state re-rendered
 *  the whole transcript — every message, thought and dialog — on every frame. */
export function BrowserView({
  imgRef,
  hasFrame,
  url,
  width,
}: {
  imgRef: RefObject<HTMLImageElement | null>
  hasFrame: boolean
  url: string
  width: number
}) {
  return (
    <aside
      style={{ width: `${width}%` }}
      className="animate-fade hidden min-h-0 shrink-0 flex-col overflow-hidden border-l border-border bg-sidebar lg:flex"
    >
      <div className="flex h-8 shrink-0 items-center gap-2 border-b border-border px-3">
        <span className="size-1.5 shrink-0 rounded-full bg-emerald-400" />
        <span className="label-caps text-foreground">Browser</span>
        <span className="label-xs ml-auto min-w-0 truncate text-muted-foreground">
          {url || 'no active page'}
        </span>
      </div>
      <div className="relative m-3 flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-lg border border-border bg-black">
        <img
          ref={imgRef}
          alt="Current browser view"
          className={`max-h-full w-full object-contain ${hasFrame ? '' : 'hidden'}`}
        />
        {!hasFrame && (
          <p className="px-4 text-center text-xs text-muted-foreground">
            The browser view appears here once a task starts.
          </p>
        )}
      </div>
    </aside>
  )
}

/** Row 12 — what the task is doing right now: plan + steps as they happen. */
export function StepList({ steps }: { steps: string[] }) {
  if (steps.length === 0) return null
  return (
    <div className="animate-fade overflow-hidden rounded-lg border border-border bg-surface">
      <div className="flex items-center justify-between border-b border-border px-2.5 py-1.5">
        <span className="label-caps text-foreground">Deterministic execution</span>
        <span className="label-xs text-muted-foreground">{steps.length} steps</span>
      </div>
      <ol className="max-h-40 overflow-auto">
        {steps.map((step, i) => (
          <li
            key={i}
            className="animate-slide-left flex gap-2 border-b border-border/40 px-2.5 py-1.5 font-mono text-[11px] last:border-0"
          >
            <span className="shrink-0 text-muted-foreground">
              {String(i + 1).padStart(2, '0')}
            </span>
            <span className="truncate text-foreground/90">{step}</span>
          </li>
        ))}
      </ol>
    </div>
  )
}

/** Row 11 — the permission prompt the agent blocks on. */
export function ApprovalPrompt({
  request,
  onAnswer,
}: {
  request: {
    id: string
    action: string
    detail: string
    risk?: string
    scope?: string
    explanation?: string
  } | null
  onAnswer: (id: string, decision: 'once' | 'chat' | 'block') => void
}) {
  const isVision = request?.action === 'vision_access'
  return (
    <DialogPrimitive.Root open={request !== null}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="dialog-overlay-anim fixed inset-0 z-50 bg-black/70 backdrop-blur-[1px]" />
        <DialogPrimitive.Content className="dialog-anim fixed left-1/2 top-1/2 z-50 w-[min(92vw,30rem)] -translate-x-1/2 -translate-y-1/2 rounded-xl border border-amber-500/40 bg-surface p-5 text-foreground shadow-[0_8px_24px_-4px_rgba(0,0,0,0.6)]">
          <div className="flex flex-wrap items-center gap-2">
            <span className="label-xs rounded border border-amber-400/30 bg-amber-400/10 px-1.5 py-0.5 text-amber-300">
              HUMAN INTERVENTION REQUIRED
            </span>
            {request?.risk && (
              <span className="label-caps text-amber-300">{request.risk}</span>
            )}
          </div>
          <DialogPrimitive.Title className="mt-2 text-[15px] font-semibold">
            {isVision ? 'Allow screen vision fallback?' : 'Permission required'}
          </DialogPrimitive.Title>
          {isVision && (
            <p className="mt-1 text-xs text-amber-300">
              Windows Automation stays in accessibility-tree mode unless you grant screen vision.
            </p>
          )}
          {request?.action && (
            <p className="mt-1 break-words text-sm font-medium text-foreground">{request.action}</p>
          )}
          <DialogPrimitive.Description className="mt-2 max-h-40 overflow-auto rounded-md border border-border bg-background p-2 break-words font-mono text-[11px] text-muted-foreground">
            {request?.detail}
          </DialogPrimitive.Description>
          {request?.explanation && (
            <p className="mt-2 text-xs text-muted-foreground">{request.explanation}</p>
          )}
          <div className="mt-4 flex flex-wrap justify-end gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => request && onAnswer(request.id, 'block')}
            >
              Block
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => request && onAnswer(request.id, 'chat')}
            >
              {isVision ? 'Allow vision for this chat' : 'Allow for This Chat'}
            </Button>
            <Button size="sm" onClick={() => request && onAnswer(request.id, 'once')}>
              Allow Once
            </Button>
          </div>
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}

/** Row 18 — the persisted execution log for one task. */
export function LogDialog({
  taskId,
  rows,
  open,
  onOpenChange,
}: {
  taskId: number | null
  rows: LogRow[]
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  const [loaded, setLoaded] = useState<number | null>(null)

  useEffect(() => {
    if (open && taskId !== null) {
      setLoaded(null)
      window.agent.send({ type: 'logs_get', task_id: taskId })
    }
  }, [open, taskId])

  useEffect(() => {
    if (taskId !== null) setLoaded(taskId)
  }, [rows, taskId])

  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="dialog-overlay-anim fixed inset-0 z-50 bg-black/70 backdrop-blur-[1px]" />
        <DialogPrimitive.Content className="dialog-anim fixed left-1/2 top-1/2 z-50 flex max-h-[80vh] w-[min(92vw,48rem)] -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-xl border border-border bg-surface p-5 text-foreground shadow-[0_8px_24px_-4px_rgba(0,0,0,0.6)]">
          <div className="flex items-center justify-between gap-2">
            <DialogPrimitive.Title className="label-caps text-foreground">
              Execution audit log
            </DialogPrimitive.Title>
            <span className="label-xs rounded border border-border bg-background px-1.5 py-0.5 text-muted-foreground">
              task #{taskId}
            </span>
          </div>
          <div className="mt-3 flex items-center justify-between border-b border-border pb-1.5">
            <span className="label-caps">Timestamp · agent · operation</span>
            <span className="label-xs text-muted-foreground">{rows.length} events</span>
          </div>
          <div className="mt-1 max-h-[62vh] min-h-0 flex-1 overflow-auto font-mono text-[11px]">
            {loaded === null && <p className="text-muted-foreground">Loading…</p>}
            {loaded !== null && rows.length === 0 && (
              <p className="text-muted-foreground">No log rows recorded.</p>
            )}
            {rows.map((row, i) => (
              <div
                key={i}
                className="flex gap-2 border-b border-border/40 py-1.5 last:border-0"
              >
                <span className="w-14 shrink-0 text-muted-foreground">
                  {row.timestamp.slice(11, 19)}
                </span>
                <span className="w-16 shrink-0 text-primary uppercase">{row.agent}</span>
                <span className={`min-w-0 break-words ${row.error ? 'text-destructive' : ''}`}>
                  {row.action}
                  {row.error ? ` — ${row.error}` : ''}
                </span>
                <span className="ml-auto shrink-0 text-muted-foreground">{row.status}</span>
              </div>
            ))}
          </div>
          <div className="mt-3 flex justify-end border-t border-border pt-3">
            <DialogPrimitive.Close asChild>
              <Button variant="outline" size="sm">
                Close
              </Button>
            </DialogPrimitive.Close>
          </div>
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}

