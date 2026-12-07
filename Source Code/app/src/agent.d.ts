export {}

declare global {
  /** Connection settings the UI is allowed to see — never includes a password. */
  type DbConfigPublic = {
    host: string
    port: number
    database: string
    username: string
  }

  interface ModelOption {
    id: string
    name: string
    free?: boolean
    supports_vision?: boolean
    supports_tools?: boolean
    is_cloud?: boolean
    context_length?: number | null
  }

  type VoiceState = 'idle' | 'recording' | 'transcribing' | 'speaking'

  type BridgeEvent =
    | { type: 'ready' }
    | { type: 'busy'; value: boolean }
    | { type: 'activity'; text: string }
    | { type: 'reply'; text: string; modality?: 'text' | 'audio' }
    | { type: 'error'; text: string }
    | { type: 'voice_state'; state: 'idle' | 'transcribing' }
    | {
        type: 'voice_transcript'
        text: string
        empty?: boolean
        provider?: string
        as_note?: boolean
      }
    | {
        type: 'voice_reply'
        text: string
        audio_b64: string | null
        mime_type: string | null
        provider: string
        use_browser_tts: boolean
      }
    | { type: 'voice_error'; text: string; request_id?: number }
    | {
        type: 'voice_settings'
        config: Record<string, unknown>
        secrets: Record<string, boolean>
      }
    | { type: 'voice_settings_saved'; ok: boolean; text: string }
    | {
        type: 'db_status'
        state: 'connected' | 'unconfigured' | 'error'
        message: string
        config: Partial<DbConfigPublic>
      }
    | { type: 'db_result'; ok: boolean; text: string; action: 'test' | 'connect' }
    | { type: 'db_schema_sql'; sql: string }
    | {
        type: 'settings'
        settings: Record<string, unknown>
        secrets: Record<string, boolean>
        provider_secrets?: Record<string, boolean>
      }
    | { type: 'settings_saved'; ok: boolean; text: string }
    | {
        type: 'models'
        provider: string
        models: ModelOption[]
        error?: string | null
      }
    | {
        type: 'model_switched'
        role: string
        from_model: string
        to_model: string
        reason: string
      }
    | {
        type: 'voice_status'
        state: 'absent' | 'downloading' | 'loading' | 'ready' | 'error'
        model: string
        downloaded: boolean
        bytes: number
        path: string
        text: string
      }
    | { type: 'voice_result'; request_id: number; text: string }
    | {
        type: 'user'
        user: AtlasUser | null
        users: AtlasUser[]
        error?: string
      }
    | { type: 'history'; rows: HistoryRow[] }
    | {
        type: 'verification'
        status: 'verified' | 'failed' | 'inconclusive'
        details: string
      }
    | { type: 'chat_loaded'; chat_id: number; rows: ChatTaskRow[] }
    | { type: 'chat_deleted'; ok: boolean; chat_id: number }
    | { type: 'schedules'; rows: ScheduleRow[] }
    | { type: 'schedule_result'; ok: boolean; schedule_id: number }
    | { type: 'logs'; task_id: number; rows: LogRow[] }
    | {
        type: 'task_status'
        state: TaskState
        text: string
        task_id: number | null
        chat_id: number | null
      }
    | { type: 'screenshot'; image: string; url: string }
    | {
        type: 'approval_request'
        id: string
        action: string
        detail: string
        risk?: string
        scope?: string
        explanation?: string
      }
    | { type: 'approval_resolved'; id: string; allow: boolean; decision?: string; reason?: string }
    | { type: 'ptt_start'; source?: 'global' }
    | { type: 'ptt_stop' }
    | { type: 'ptt_cancel' }
    | { type: 'ptt_global_status'; registered: boolean }

  /** Where a task is in its life. Drives the status chip and the header badge. */
  type TaskState =
    | 'idle'
    | 'running'
    | 'planned'
    | 'step'
    | 'denied'
    | 'needs_input'
    | 'completed'
    | 'failed'
    | 'stopped'
    | 'interrupted'

  /** Independent verification outcome for a finished task. */
  type VerificationStatus = 'verified' | 'failed' | 'inconclusive'

  interface LogRow {
    agent: string
    action: string
    status: string
    error: string
    timestamp: string
  }

  interface AtlasUser {
    user_id: number
    name: string
    email: string
    created_at: string
  }

  interface HistoryRow {
    chat_id: number
    task_id: number
    description: string
    status: string
    created_at: string
    completed_at: string
    agent: string
    user_name: string
    result_status: string
    summary: string
    verification_status?: VerificationStatus | ''
  }

  /** One task inside a stored chat, as the transcript replay needs it. */
  interface ChatTaskRow {
    task_id: number
    description: string
    status: string
    summary: string
    verification_status?: VerificationStatus | ''
  }

  /** One `scheduled_tasks` row, as the Schedules dialog needs it. */
  interface ScheduleRow {
    schedule_id: number
    description: string
    interval_minutes: number
    next_run_at: string
    last_run_at: string
    last_status: string
    run_count: number
    enabled: boolean
  }

  /** What the dialogs send back. The password is only ever a write-only field. */
  type DbConfigInput = Partial<DbConfigPublic> & { password?: string }

  interface Window {
    agent: {
      send: (
        msg:
          | { type: 'chat' | 'note'; text: string }
          | {
              type:
                | 'stop'
                | 'reset'
                | 'exit'
                | 'status'
                | 'db_config'
                | 'db_schema'
                | 'settings_get'
                | 'voice_settings_get'
                | 'user_get'
            }
          | { type: 'settings_set'; patch: Record<string, unknown> }
          | {
              type: 'models_list'
              provider: string
              refresh?: boolean
              endpoint_url?: string
              api_key?: string
            }
          | { type: 'voice_settings_set'; patch: Record<string, unknown> }
          | { type: 'voice_audio'; audio_b64: string; mime_type: string }
          | { type: 'voice_status_get' }
          | { type: 'voice_prepare' }
          | { type: 'voice_transcribe'; audio: string; request_id: number }
          | { type: 'user_select'; text: string; password?: string }
          | { type: 'user_login'; text: string; password: string }
          | { type: 'user_logout' }
          | { type: 'chat_load'; chat_id: number }
          | { type: 'chat_delete'; chat_id: number }
          | { type: 'history_get'; limit?: number }
          | { type: 'schedules_get' }
          | { type: 'schedule_cancel'; schedule_id: number }
          | { type: 'logs_get'; task_id: number }
          | {
              type: 'approval_response'
              id: string
              decision?: 'once' | 'chat' | 'block'
              allow?: boolean
              all?: boolean
            }
          | { type: 'db_test' | 'db_connect'; config: DbConfigInput },
      ) => void
      notifyOverlay?: (payload: {
        state: VoiceState
        level?: number
        elapsedMs?: number
        forceOverlay?: boolean
      }) => void
      onEvent: (cb: (event: BridgeEvent) => void) => () => void
    }
  }
}