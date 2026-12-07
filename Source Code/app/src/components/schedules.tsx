import { useEffect, useState } from 'react'
import { Dialog as DialogPrimitive } from 'radix-ui'
import { Button } from '@/components/ui/button'

/** How often a schedule repeats, in words. Mirrors scheduler.cadence_text. */
function cadence(intervalMinutes: number) {
  const every = intervalMinutes || 0
  if (!every) return 'once'
  if (every % 1440 === 0) return `every ${every / 1440} day(s)`
  if (every % 60 === 0) return `every ${every / 60} hour(s)`
  return `every ${every} minutes`
}

function when(stamp: string) {
  return stamp ? stamp.slice(0, 16).replace('T', ' ') : ''
}

/** Everything scheduled to run later, read straight from PostgreSQL. */
export function SchedulesDialog({
  open,
  onOpenChange,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  const [rows, setRows] = useState<ScheduleRow[] | null>(null)
  const [includeFinished, setIncludeFinished] = useState(false)

  useEffect(
    () =>
      window.agent.onEvent((event) => {
        if (event.type === 'schedules') setRows(event.rows)
        // A cancel comes back as a result; refresh so the row disappears
        // without the user having to reopen the dialog.
        if (event.type === 'schedule_result') {
          window.agent.send({ type: 'schedules_get' })
        }
      }),
    [],
  )

  useEffect(() => {
    if (!open) return
    setRows(null)
    window.agent.send({ type: 'schedules_get' })
  }, [open])

  const active = rows?.filter((r) => r.enabled) ?? []
  const finished = rows?.filter((r) => !r.enabled) ?? []
  const shown = includeFinished ? (rows ?? []) : active

  function cancel(id: number) {
    window.agent.send({ type: 'schedule_cancel', schedule_id: id })
  }

  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="dialog-overlay-anim fixed inset-0 z-50 bg-black/70 backdrop-blur-[1px]" />
        <DialogPrimitive.Content className="dialog-anim fixed left-1/2 top-1/2 z-50 flex max-h-[80vh] w-[min(92vw,44rem)] -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-xl border border-border bg-surface p-5 text-foreground shadow-[0_8px_24px_-4px_rgba(0,0,0,0.6)]">
          <div className="flex items-center justify-between gap-2 border-b border-border pb-3">
            <DialogPrimitive.Title className="label-caps text-foreground">
              Scheduled autonomous tasks
            </DialogPrimitive.Title>
            <span className="label-xs rounded-full border border-border bg-background px-2 py-0.5 text-muted-foreground">
              {rows?.length ?? 0} total
            </span>
          </div>
          <DialogPrimitive.Description className="mt-2 text-xs text-muted-foreground">
            Tasks that run on their own, soonest first. They run while ATLAS is open.
          </DialogPrimitive.Description>

          <div className="mt-3 max-h-[60vh] min-h-0 space-y-2 overflow-auto pr-1">
            {rows === null && <p className="text-xs text-muted-foreground">Loading…</p>}
            {rows?.length === 0 && (
              <p className="text-xs text-muted-foreground">
                Nothing scheduled. Ask for something like &ldquo;every morning at 8, summarise my
                news&rdquo; and it will appear here.
              </p>
            )}
            {rows && rows.length > 0 && !includeFinished && active.length === 0 && (
              <p className="text-xs text-muted-foreground">
                Nothing is due. {finished.length} already-ran schedule
                {finished.length === 1 ? '' : 's'} hidden — tick Show finished.
              </p>
            )}

            {shown.map((row) => (
              <div key={row.schedule_id} className="rounded-lg border border-border bg-background/40 p-3">
                <div className="flex items-start justify-between gap-3">
                  <p className="text-sm">{row.description || '(no description)'}</p>
                  <span
                    className={`label-xs shrink-0 rounded border px-1.5 py-0.5 ${
                      row.enabled
                        ? 'border-sky-400/20 bg-sky-400/10 text-sky-300'
                        : 'border-border bg-surface text-muted-foreground'
                    }`}
                  >
                    {row.enabled ? 'ACTIVE' : 'FINISHED'}
                  </span>
                </div>
                <p className="label-xs mt-1 text-muted-foreground">
                  {cadence(row.interval_minutes)} · next {when(row.next_run_at) || '—'}
                  {row.run_count > 0 ? ` · ran ${row.run_count}x` : ''}
                  {row.last_run_at ? ` · last ${when(row.last_run_at)}` : ''}
                </p>
                <div className="mt-2 flex gap-2">
                  {row.enabled && (
                    <Button variant="ghost" size="sm" onClick={() => cancel(row.schedule_id)}>
                      Cancel schedule
                    </Button>
                  )}
                </div>
              </div>
            ))}
          </div>

          <div className="mt-4 flex items-center justify-between gap-2">
            {rows && rows.length > finished.length && (
              <label className="flex items-center gap-2 text-xs text-muted-foreground">
                <input
                  type="checkbox"
                  checked={includeFinished}
                  onChange={(e) => setIncludeFinished(e.target.checked)}
                />
                Show finished ({finished.length})
              </label>
            )}
            <div className="ml-auto flex gap-2">
              <Button variant="ghost" size="sm" onClick={() => window.agent.send({ type: 'schedules_get' })}>
                Refresh
              </Button>
              <DialogPrimitive.Close asChild>
                <Button variant="outline" size="sm">
                  Close
                </Button>
              </DialogPrimitive.Close>
            </div>
          </div>
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}