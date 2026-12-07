import { useEffect, useState } from 'react'
import { Dialog as DialogPrimitive } from 'radix-ui'
import { Button } from '@/components/ui/button'

const FIELD =
  'w-full rounded-md border border-input bg-surface px-3 py-2 text-sm outline-none transition-colors focus-visible:border-outline focus-visible:ring-[3px] focus-visible:ring-ring/20'

const STATUS_TONE: Record<string, string> = {
  completed: 'text-emerald-400',
  failed: 'text-destructive',
  stopped: 'text-amber-400',
  running: 'text-sky-400',
}

function when(stamp: string) {
  return stamp ? stamp.slice(0, 16).replace('T', ' ') : ''
}

/** Past tasks for the signed-in user, read straight from PostgreSQL. */
export function HistoryDialog({
  open,
  onOpenChange,
  onOpenTask,
  onOpenLog,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  onOpenTask: (row: HistoryRow) => void
  onOpenLog: (row: HistoryRow) => void
}) {
  const [rows, setRows] = useState<HistoryRow[] | null>(null)

  useEffect(
    () =>
      window.agent.onEvent((event) => {
        if (event.type === 'history') setRows(event.rows)
      }),
    [],
  )

  useEffect(() => {
    if (!open) return
    setRows(null)
    window.agent.send({ type: 'history_get', limit: 50 })
  }, [open])

  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="dialog-overlay-anim fixed inset-0 z-50 bg-black/60" />
        <DialogPrimitive.Content className="dialog-anim fixed left-1/2 top-1/2 z-50 max-h-[80vh] w-[min(92vw,44rem)] -translate-x-1/2 -translate-y-1/2 overflow-hidden rounded-lg border border-border bg-background p-5 text-foreground shadow-lg">
          <DialogPrimitive.Title className="text-sm font-semibold">
            Task history
          </DialogPrimitive.Title>
          <DialogPrimitive.Description className="mt-1 text-xs text-muted-foreground">
            Every task you ran, newest first — stored in PostgreSQL.
          </DialogPrimitive.Description>

          <div className="mt-4 max-h-[60vh] space-y-2 overflow-auto pr-1">
            {rows === null && <p className="text-xs text-muted-foreground">Loading…</p>}
            {rows?.length === 0 && (
              <p className="text-xs text-muted-foreground">
                Nothing yet. Tasks you run will show up here.
              </p>
            )}
            {rows?.map((row) => (
              <div key={row.task_id} className="rounded-md border border-border p-3">
                <div className="flex items-start justify-between gap-3">
                  <p className="text-sm">{row.description || '(no description)'}</p>
                  <span className={`shrink-0 text-xs ${STATUS_TONE[row.status] ?? 'text-muted-foreground'}`}>
                    {row.status}
                  </span>
                </div>
                <p className="mt-1 text-[11px] text-muted-foreground">
                  {when(row.created_at)} · {row.agent || 'browser'}
                  {row.user_name ? ` · ${row.user_name}` : ''}
                </p>
                {row.summary && (
                  <details className="mt-2 text-xs">
                    <summary className="cursor-pointer select-none text-muted-foreground">
                      Result
                    </summary>
                    <p className="mt-1 whitespace-pre-wrap">{row.summary}</p>
                  </details>
                )}
                <div className="mt-2 flex gap-2">
                  <Button variant="ghost" size="sm" onClick={() => onOpenTask(row)}>
                    Open in chat
                  </Button>
                  <Button variant="ghost" size="sm" onClick={() => onOpenLog(row)}>
                    Execution log
                  </Button>
                </div>
              </div>
            ))}
          </div>

          <div className="mt-4 flex justify-end">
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

/** Who is running the agent — a record-keeping identity, not a login. */
export function UserSetup({
  selected,
  message,
  onSwitch,
}: {
  selected: AtlasUser | null
  message?: string
  onSwitch: () => void
}) {
  const [name, setName] = useState('')
  const [password, setPassword] = useState('')

  const login = () => {
    if (!name.trim()) return
    window.agent.send({ type: 'user_login', text: name.trim(), password })
  }

  const logout = () => {
    window.agent.send({ type: 'user_logout' })
  }

  return (
    <div className="animate-fade flex h-screen items-center justify-center bg-background p-6 text-foreground">
      <div className="w-full max-w-sm space-y-4 rounded-xl border border-border bg-surface p-5">
        <div className="border-b border-border pb-3">
          <span className="label-caps">Operator session</span>
          <h1 className="mt-0.5 text-[15px] font-semibold">Sign in to ATLAS</h1>
        </div>
        <p className="text-xs text-muted-foreground">
          {message || 'Sign in to access your chats'}
        </p>

        {selected ? (
          <div className="space-y-3">
            <p className="text-sm">
              Signed in as <span className="font-medium">{selected.name}</span>
            </p>
            <div className="flex gap-2">
              <Button size="sm" onClick={onSwitch}>
                Switch account
              </Button>
              <Button size="sm" variant="outline" onClick={logout}>
                Sign out
              </Button>
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            <div className="space-y-2">
              <input
                className={FIELD}
                placeholder="Username"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
              <input
                className={FIELD}
                type="password"
                placeholder="Password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && login()}
              />
            </div>
            <Button size="sm" disabled={!name.trim()} onClick={login} className="w-full">
              Sign in / Register
            </Button>
            <p className="text-xs text-muted-foreground text-center">
              New users will be registered automatically
            </p>
          </div>
        )}
      </div>
    </div>
  )
}