import { useEffect, useState } from 'react'
import { Button } from '@/components/ui/button'
import { Pin, PinOff, Plus, MessageSquare, ScrollText, Trash2 } from 'lucide-react'

const PINNED_KEY = (userId: number | null) => `atlas:pinned:${userId || 'anon'}`

function getPinned(userId: number | null): number[] {
  try {
    const raw = localStorage.getItem(PINNED_KEY(userId))
    if (!raw) return []
    const arr = JSON.parse(raw)
    return Array.isArray(arr) ? arr : []
  } catch {
    return []
  }
}

function setPinned(userId: number | null, ids: number[]) {
  try {
    localStorage.setItem(PINNED_KEY(userId), JSON.stringify(ids))
  } catch {}
}

export function ChatSidebar({
  userId,
  activeChatId,
  onNewChat,
  onSelectChat,
  onOpenLog,
  onDeleteChat,
  footer,
}: {
  userId: number | null
  activeChatId: number | null
  onNewChat: () => void
  onSelectChat: (row: HistoryRow) => void
  onOpenLog: (row: HistoryRow) => void
  onDeleteChat: (row: HistoryRow) => void
  footer?: React.ReactNode
}) {
  const [chats, setChats] = useState<HistoryRow[]>([])
  const [pinned, setPinnedIds] = useState<number[]>([])

  useEffect(() => {
    setPinnedIds(getPinned(userId))
  }, [userId])

  useEffect(() => {
    const refresh = () => window.agent.send({ type: 'history_get', limit: 50 })
    const done = new Set(['completed', 'failed', 'stopped', 'interrupted'])
    const unsubscribe = window.agent.onEvent((event) => {
      if (event.type === 'history') {
        setChats(event.rows || [])
      } else if (
        (event.type === 'task_status' && done.has(event.state)) ||
        // New chat / reset: pick up the chat that just ended.
        event.type === 'ready'
      ) {
        refresh()
      }
    })
    return () => unsubscribe()
  }, [])

  useEffect(() => {
    if (userId) {
      window.agent.send({ type: 'history_get', limit: 50 })
    }
  }, [userId])

  const togglePin = (chatId: number, e: React.MouseEvent) => {
    e.stopPropagation()
    const newPinned = pinned.includes(chatId)
      ? pinned.filter((id) => id !== chatId)
      : [...pinned, chatId]
    setPinnedIds(newPinned)
    setPinned(userId, newPinned)
  }

  const pinnedChats = chats.filter((c) => pinned.includes(c.chat_id))
  const recentChats = chats.filter((c) => !pinned.includes(c.chat_id))

  const row = (chat: HistoryRow, isPinned: boolean) => (
    <button
      key={chat.chat_id}
      onClick={() => onSelectChat(chat)}
      className={`group flex w-full items-center gap-2 rounded-lg border-l-2 py-1.5 pr-1 pl-2 text-left transition-colors duration-150 ${
        activeChatId === chat.chat_id
          ? 'border-primary bg-surface-high font-semibold text-primary'
          : 'border-transparent text-muted-foreground hover:bg-surface hover:text-foreground'
      }`}
    >
      <MessageSquare className="h-3.5 w-3.5 shrink-0" />
      <span className="min-w-0 flex-1 truncate text-xs">{chat.description || 'Untitled'}</span>
      <span
        onClick={(e) => {
          e.stopPropagation()
          onOpenLog(chat)
        }}
        className="opacity-0 group-hover:opacity-100"
        title="Execution log"
      >
        <ScrollText className="h-3 w-3" />
      </span>
      <span onClick={(e) => togglePin(chat.chat_id, e)} className="opacity-0 group-hover:opacity-100">
        {isPinned ? <PinOff className="h-3 w-3" /> : <Pin className="h-3 w-3" />}
      </span>
      <span
        onClick={(e) => {
          e.stopPropagation()
          onDeleteChat(chat)
        }}
        className="opacity-0 group-hover:opacity-100"
        title="Delete chat"
      >
        <Trash2 className="h-3 w-3" />
      </span>
    </button>
  )

  const section = (label: string, rows: HistoryRow[], pinned: boolean) =>
    rows.length > 0 && (
      <div className="flex flex-col gap-1">
        <div className="flex items-center justify-between px-1 py-1">
          <span className="label-caps">{label}</span>
          <span className="label-xs text-muted-foreground">{rows.length}</span>
        </div>
        <nav className="flex flex-col gap-0.5">{rows.map((chat) => row(chat, pinned))}</nav>
      </div>
    )

  return (
    <div className="animate-slide-left flex h-screen w-64 shrink-0 flex-col border-r border-border bg-sidebar">
      <div className="flex min-h-0 flex-1 flex-col gap-3 p-2.5">
        <Button
          variant="outline"
          className="w-full justify-start gap-2 border-border bg-surface-high font-medium"
          onClick={onNewChat}
        >
          <Plus className="h-4 w-4 text-primary" />
          New task
          <span className="label-xs ml-auto rounded border border-border bg-background px-1 py-0.5 text-muted-foreground">
            ⌘K
          </span>
        </Button>
        <div className="flex flex-1 flex-col gap-3 overflow-y-auto">
          {section('Pinned', pinnedChats, true)}
          {section('Recent sessions', recentChats, false)}
          {chats.length === 0 && (
            <p className="px-1 py-2 text-xs text-muted-foreground">
              No sessions yet. Your tasks are listed here once they finish.
            </p>
          )}
        </div>
      </div>
      {footer}
    </div>
  )
}
