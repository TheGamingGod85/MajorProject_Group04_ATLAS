import { useEffect, useState } from 'react'
import { Dialog as DialogPrimitive } from 'radix-ui'
import { Cpu, Database, Globe, Mic, Monitor, RefreshCw, ShieldAlert, X } from 'lucide-react'
import { Button } from '@/components/ui/button'

type SettingsTab = 'models' | 'browser' | 'windows' | 'voice' | 'database' | 'agent'

const FIELD =
  'w-full rounded-md border border-input bg-surface px-3 py-2 text-sm outline-none transition-colors focus-visible:border-outline focus-visible:ring-[3px] focus-visible:ring-ring/20'
const LABEL = 'label-caps block'
const DEFAULTS = { host: 'localhost', port: '5432', database: 'atlas', username: 'postgres' }

type Fields = typeof DEFAULTS & { password: string }

function toFields(config?: Partial<DbConfigPublic>): Fields {
  return {
    host: config?.host || DEFAULTS.host,
    port: config?.port ? String(config.port) : DEFAULTS.port,
    database: config?.database || DEFAULTS.database,
    username: config?.username || DEFAULTS.username,
    password: '', // write-only: never prefilled, never displayed
  }
}

function toInput(fields: Fields): DbConfigInput {
  return {
    host: fields.host.trim(),
    port: Number(fields.port) || 5432,
    database: fields.database.trim(),
    username: fields.username.trim(),
    password: fields.password,
  }
}

/** Latest db_* outcome, whatever button produced it. */
function useDbResult() {
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null)
  useEffect(
    () =>
      window.agent.onEvent((event) => {
        if (event.type === 'db_result') setResult({ ok: event.ok, text: event.text })
      }),
    [],
  )
  return result
}

/** Copy SQL Schema: ask the backend for the script, put it on the clipboard. */
function useSchemaCopy() {
  const [fallback, setFallback] = useState<string | null>(null)
  const [note, setNote] = useState<string | null>(null)
  useEffect(
    () =>
      window.agent.onEvent((event) => {
        if (event.type !== 'db_schema_sql') return
        setFallback(null)
        const clipboard = navigator.clipboard
        if (!clipboard) {
          setFallback(event.sql)
          setNote('Clipboard unavailable — select and copy the SQL below.')
          return
        }
        clipboard
          .writeText(event.sql)
          .then(() => setNote('Schema SQL copied to the clipboard.'))
          .catch(() => {
            setFallback(event.sql)
            setNote('Clipboard unavailable — select and copy the SQL below.')
          })
      }),
    [],
  )
  return {
    note,
    fallback,
    copy: () => window.agent.send({ type: 'db_schema' }),
  }
}

function Status({ result, note }: { result: { ok: boolean; text: string } | null; note: string | null }) {
  const text = result?.text ?? note
  if (!text) return null
  const good = result ? result.ok : true
  return <p className={`text-xs ${good ? 'text-emerald-400' : 'text-destructive'}`}>{text}</p>
}

function FieldsForm({
  fields,
  setFields,
  password = true,
}: {
  fields: Fields
  setFields: (next: Fields) => void
  password?: boolean
}) {
  const set = (key: keyof Fields) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setFields({ ...fields, [key]: e.target.value })

  return (
    <div className="grid grid-cols-2 gap-3">
      <div>
        <label className={LABEL} htmlFor="db-host">
          Host
        </label>
        <input id="db-host" className={`${FIELD} mt-1`} value={fields.host} onChange={set('host')} />
      </div>
      <div>
        <label className={LABEL} htmlFor="db-port">
          Port
        </label>
        <input id="db-port" className={`${FIELD} mt-1`} value={fields.port} onChange={set('port')} />
      </div>
      <div>
        <label className={LABEL} htmlFor="db-name">
          Database name
        </label>
        <input id="db-name" className={`${FIELD} mt-1`} value={fields.database} onChange={set('database')} />
      </div>
      <div>
        <label className={LABEL} htmlFor="db-user">
          Username
        </label>
        <input id="db-user" className={`${FIELD} mt-1`} value={fields.username} onChange={set('username')} />
      </div>
      {password && (
        <div className="col-span-2">
          <label className={LABEL} htmlFor="db-pass">
            Password
          </label>
          <input
            id="db-pass"
            type="password"
            autoComplete="off"
            className={`${FIELD} mt-1`}
            value={fields.password}
            onChange={set('password')}
          />
        </div>
      )}
    </div>
  )
}

function SchemaFallback({ sql }: { sql: string }) {
  return (
    <pre className="max-h-48 overflow-auto rounded-md border border-border bg-muted/40 p-2 text-[11px]">
      {sql}
    </pre>
  )
}

/**
 * First-run gate: blocks the chat until PostgreSQL is reachable and the ATLAS
 * tables exist. Nothing here touches the database directly — the bridge does.
 */
export function DatabaseSetup({ initial, message }: { initial?: Partial<DbConfigPublic>; message?: string }) {
  const [fields, setFields] = useState<Fields>(() => toFields(initial))
  const result = useDbResult()
  const { note, fallback, copy } = useSchemaCopy()

  return (
    <div className="animate-fade flex h-screen items-center justify-center bg-background p-6 text-foreground">
      <div className="w-full max-w-md space-y-4 rounded-xl border border-border bg-surface p-5">
        <div className="flex items-center justify-between gap-2 border-b border-border pb-3">
          <div>
            <span className="label-caps">Database / session setup</span>
            <h1 className="mt-0.5 text-[15px] font-semibold">PostgreSQL required</h1>
          </div>
          <span className="label-xs rounded-full border border-border bg-background px-2 py-0.5 text-muted-foreground">
            ATLAS
          </span>
        </div>
        <p className="text-xs text-muted-foreground">
          {message || 'Connect ATLAS to PostgreSQL to continue.'}
        </p>

        <FieldsForm fields={fields} setFields={setFields} />

        <div className="flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={copy}>
            Copy SQL Schema
          </Button>
          <Button
            variant="secondary"
            size="sm"
            onClick={() => window.agent.send({ type: 'db_test', config: toInput(fields) })}
          >
            Test Connection
          </Button>
          <Button size="sm" onClick={() => window.agent.send({ type: 'db_connect', config: toInput(fields) })}>
            Connect
          </Button>
        </div>

        <Status result={result} note={note} />
        {fallback && <SchemaFallback sql={fallback} />}
      </div>
    </div>
  )
}

type CatalogEntry = {
  models: ModelOption[]
  loading: boolean
  error: string | null
}

function formatModelLabel(m: ModelOption, preferVision: boolean): string {
  const tags: string[] = []
  if (m.free) tags.push('Free')
  else if (m.is_cloud) tags.push('Cloud')
  else tags.push('Local')
  if (preferVision && m.supports_vision) tags.push('Vision')
  return `${m.name || m.id} [${tags.join(' · ')}]`
}

function ModelPicker({
  id,
  label,
  value,
  entry,
  preferVision = false,
  onRefresh,
  onChange,
}: {
  id: string
  label: string
  value: string
  entry?: CatalogEntry
  preferVision?: boolean
  onRefresh: () => void
  onChange: (next: string) => void
}) {
  const models = entry?.models ?? []
  const loading = Boolean(entry?.loading)
  const inList = models.some((m) => m.id === value)
  const [customMode, setCustomMode] = useState(false)

  const selectValue = customMode ? '__custom__' : value || ''

  return (
    <div>
      <div className="flex items-center justify-between gap-2">
        <label className={LABEL} htmlFor={id}>
          {label}
        </label>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          title="Refresh available models"
          className="flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground disabled:opacity-50"
        >
          <RefreshCw className={`size-3 ${loading ? 'animate-spin' : ''}`} />
          {loading ? 'Loading…' : 'Refresh'}
        </button>
      </div>

      {!customMode ? (
        <select
          id={id}
          className={`${FIELD} mt-1`}
          value={selectValue}
          onChange={(e) => {
            if (e.target.value === '__custom__') {
              setCustomMode(true)
            } else {
              onChange(e.target.value)
            }
          }}
        >
          {!inList && value && (
            <option value={value}>{value} (current)</option>
          )}
          {models.length === 0 && !value && (
            <option value="">{loading ? 'Loading models…' : 'No models loaded'}</option>
          )}
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {formatModelLabel(m, preferVision)}
            </option>
          ))}
          <option value="__custom__">Custom model ID…</option>
        </select>
      ) : (
        <div className="mt-1 flex gap-1.5">
          <input
            id={id}
            className={FIELD}
            value={value}
            placeholder="e.g. google/gemma-4-31b-it:free"
            onChange={(e) => onChange(e.target.value)}
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => setCustomMode(false)}
          >
            List
          </Button>
        </div>
      )}

      {entry?.error && (
        <p className="mt-1 text-[11px] text-amber-400">{entry.error}</p>
      )}
    </div>
  )
}

/** Settings → Models / Browser / Windows sections sharing one persisted draft. */
function AppSettings({
  tab,
  values,
  secrets,
  providerSecrets,
  catalog,
  savedNote,
  onRequestModels,
}: {
  tab: 'models' | 'browser' | 'windows' | 'voice' | 'agent'
  values: Record<string, unknown> | null
  secrets: Record<string, boolean>
  providerSecrets: Record<string, boolean>
  catalog: Record<string, CatalogEntry>
  savedNote: { ok: boolean; text: string } | null
  onRequestModels: (
    provider: string,
    refresh?: boolean,
    extra?: { endpointUrl?: string; apiKey?: string },
  ) => void
}) {
  const [draft, setDraft] = useState<Record<string, string>>({})
  const [apiKey, setApiKey] = useState('')
  const [openrouterKey, setOpenrouterKey] = useState('')
  const [nvidiaKey, setNvidiaKey] = useState('')
  const [customKey, setCustomKey] = useState('')
  const [voiceKey, setVoiceKey] = useState('')
  const [voice, setVoice] = useState<{
    state: string
    downloaded: boolean
    bytes: number
    text: string
  } | null>(null)

  useEffect(() => {
    if (!values) return
    const next: Record<string, string> = {}
    for (const [key, value] of Object.entries(values)) {
      next[key] = value === null || value === undefined ? '' : String(value)
    }
    setDraft(next)
    setApiKey('')
    setOpenrouterKey('')
    setNvidiaKey('')
    setCustomKey('')
    setVoiceKey('')
  }, [values])

  useEffect(() => {
    const unsubscribe = window.agent.onEvent((event) => {
      if (event.type === 'voice_status') setVoice(event)
    })
    window.agent.send({ type: 'voice_status_get' })
    return unsubscribe
  }, [])

  const set = (key: string) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setDraft({ ...draft, [key]: e.target.value })
  const setBool = (key: string) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setDraft({ ...draft, [key]: e.target.checked ? 'true' : 'false' })

  const requestProviderModels = (provider: string, refresh: boolean, nextEndpoint?: string) => {
    if (provider === 'custom') {
      onRequestModels(provider, refresh, {
        endpointUrl: nextEndpoint ?? draft.custom_endpoint_url ?? '',
        apiKey: customKey.trim() || undefined,
      })
    } else {
      onRequestModels(provider, refresh)
    }
  }

  const handleProviderChange = (
    providerKey: 'planner_provider' | 'executor_provider',
    modelKey: 'model' | 'executor_model',
  ) => (e: React.ChangeEvent<HTMLSelectElement>) => {
    const nextProv = e.target.value
    const loaded = catalog[nextProv]?.models ?? []
    let nextModel = draft[modelKey] ?? ''
    if (loaded.length > 0 && !loaded.some((m) => m.id === nextModel)) {
      nextModel = loaded[0].id
    } else if (nextProv === 'openrouter' && !nextModel.includes('/')) {
      nextModel = 'google/gemma-4-31b-it:free'
    } else if (nextProv === 'ollama' && nextModel.includes(':free')) {
      nextModel = modelKey === 'executor_model' ? 'qwen3-vl:8b' : 'qwen3.5:9b'
    }
    setDraft({ ...draft, [providerKey]: nextProv, [modelKey]: nextModel })
    requestProviderModels(nextProv, false)
  }

  const save = () => {
    const patch: Record<string, unknown> = { ...draft }
    if (apiKey.trim()) patch.browserbase_api_key = apiKey
    if (openrouterKey.trim()) patch.openrouter_api_key = openrouterKey
    if (nvidiaKey.trim()) patch.nvidia_api_key = nvidiaKey
    else if (voiceKey.trim()) patch.nvidia_api_key = voiceKey
    if (customKey.trim()) patch.custom_api_key = customKey
    window.agent.send({ type: 'settings_set', patch })
    setApiKey('')
    setOpenrouterKey('')
    setNvidiaKey('')
    setCustomKey('')
    setVoiceKey('')
  }

  const plannerProv = draft.planner_provider ?? 'openrouter'
  const executorProv = draft.executor_provider ?? 'ollama'
  const usesCustom = plannerProv === 'custom' || executorProv === 'custom'
  const customFetching = Boolean(catalog.custom?.loading)

  return (
    <section className="space-y-4">
      {tab === 'models' && (
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label className={LABEL} htmlFor="set-provider">
              Planner provider
            </label>
            <select
              id="set-provider"
              className={`${FIELD} mt-1`}
              value={plannerProv}
              onChange={handleProviderChange('planner_provider', 'model')}
            >
              <option value="openrouter">OpenRouter (Free Cloud)</option>
              <option value="ollama">Ollama (Local &amp; Cloud)</option>
              <option value="nvidia">NVIDIA NIM (Cloud)</option>
              <option value="custom">Custom Endpoint (OpenAI-compatible)</option>
            </select>
          </div>
          <ModelPicker
            id="set-model"
            label="Planner model"
            value={draft.model ?? ''}
            entry={catalog[plannerProv]}
            onRefresh={() => requestProviderModels(plannerProv, true)}
            onChange={(next) => setDraft({ ...draft, model: next })}
          />

          <div>
            <label className={LABEL} htmlFor="set-exec-provider">
              Executor provider
            </label>
            <select
              id="set-exec-provider"
              className={`${FIELD} mt-1`}
              value={executorProv}
              onChange={handleProviderChange('executor_provider', 'executor_model')}
            >
              <option value="ollama">Ollama (Local &amp; Cloud)</option>
              <option value="openrouter">OpenRouter (Free Cloud)</option>
              <option value="nvidia">NVIDIA NIM (Cloud)</option>
              <option value="custom">Custom Endpoint (OpenAI-compatible)</option>
            </select>
          </div>
          <ModelPicker
            id="set-exec-model"
            label="Executor model (Browser &amp; Windows)"
            value={draft.executor_model ?? ''}
            entry={catalog[executorProv]}
            preferVision
            onRefresh={() => requestProviderModels(executorProv, true)}
            onChange={(next) => setDraft({ ...draft, executor_model: next })}
          />

          {usesCustom && (
            <div className="col-span-2 rounded-lg border border-edge/80 bg-surface/40 p-3 grid grid-cols-2 gap-3">
              <div className="col-span-2">
                <label className={LABEL} htmlFor="set-custom-endpoint">
                  Custom endpoint URL (OpenAI-compatible)
                </label>
                <div className="mt-1 flex items-center gap-2">
                  <input
                    id="set-custom-endpoint"
                    type="url"
                    autoComplete="off"
                    className={FIELD}
                    placeholder="http://localhost:1234/v1  or  https://api.example.com/v1"
                    value={draft.custom_endpoint_url ?? ''}
                    onChange={set('custom_endpoint_url')}
                  />
                  <button
                    type="button"
                    disabled={customFetching || !(draft.custom_endpoint_url ?? '').trim()}
                    onClick={() => requestProviderModels('custom', true)}
                    className="shrink-0 px-3 py-1.5 rounded-md border border-edge bg-panel text-[12px] text-ink hover:border-accent/60 hover:text-accent disabled:opacity-45 cursor-pointer disabled:cursor-default transition-colors"
                  >
                    {customFetching ? 'Fetching…' : 'Fetch models'}
                  </button>
                </div>
              </div>
              <div className="col-span-2">
                <label className={LABEL} htmlFor="set-custom-key">
                  Custom endpoint API key{' '}
                  {providerSecrets.custom_api_key
                    ? '(set — leave blank to keep)'
                    : '(optional — if endpoint requires Bearer auth)'}
                </label>
                <input
                  id="set-custom-key"
                  type="password"
                  autoComplete="off"
                  className={`${FIELD} mt-1`}
                  placeholder={providerSecrets.custom_api_key ? '••••••••' : 'sk-... (optional)'}
                  value={customKey}
                  onChange={(e) => setCustomKey(e.target.value)}
                />
              </div>
            </div>
          )}

          <div>
            <label className={LABEL} htmlFor="set-iterations">
              Max executor iterations
            </label>
            <input
              id="set-iterations"
              className={`${FIELD} mt-1`}
              value={draft.max_iterations ?? ''}
              onChange={set('max_iterations')}
            />
          </div>
          <div>
            <label className={LABEL} htmlFor="set-keepalive">
              Ollama GPU keep-alive
            </label>
            <input
              id="set-keepalive"
              className={`${FIELD} mt-1`}
              placeholder="30m, 1h, -1"
              value={draft.keep_alive ?? ''}
              onChange={set('keep_alive')}
            />
          </div>

          <div className="col-span-2">
            <label className={LABEL} htmlFor="set-openrouter-key">
              OpenRouter API key{' '}
              {providerSecrets.openrouter_api_key ? '(set — leave blank to keep)' : '(not set)'}
            </label>
            <input
              id="set-openrouter-key"
              type="password"
              autoComplete="off"
              className={`${FIELD} mt-1`}
              placeholder={providerSecrets.openrouter_api_key ? '••••••••' : 'sk-or-v1-...'}
              value={openrouterKey}
              onChange={(e) => setOpenrouterKey(e.target.value)}
            />
          </div>
          <div className="col-span-2">
            <label className={LABEL} htmlFor="set-nvidia-key">
              NVIDIA API key{' '}
              {providerSecrets.nvidia_api_key ? '(set — leave blank to keep)' : '(optional — for NVIDIA NIM)'}
            </label>
            <input
              id="set-nvidia-key"
              type="password"
              autoComplete="off"
              className={`${FIELD} mt-1`}
              placeholder={providerSecrets.nvidia_api_key ? '••••••••' : 'nvapi-...'}
              value={nvidiaKey}
              onChange={(e) => setNvidiaKey(e.target.value)}
            />
          </div>
        </div>
      )}

      {tab === 'browser' && (
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label className={LABEL} htmlFor="set-env">
              Browser environment
            </label>
            <select id="set-env" className={`${FIELD} mt-1`} value={draft.env ?? 'playwright'} onChange={set('env')}>
              <option value="playwright">Playwright (fresh Chromium)</option>
              <option value="edge">Microsoft Edge (your profile)</option>
              <option value="browserbase">Browserbase (cloud)</option>
            </select>
          </div>
          <div>
            <label className={LABEL} htmlFor="set-browser-vision">
              Browser perception mode
            </label>
            <select
              id="set-browser-vision"
              className={`${FIELD} mt-1`}
              value={draft.browser_vision_mode ?? 'tree_first'}
              onChange={set('browser_vision_mode')}
            >
              <option value="tree_first">DOM tree first + auto vision fallback</option>
              <option value="tree_ask">DOM tree first + ask for vision</option>
              <option value="always">Always send screenshots (classic vision)</option>
            </select>
          </div>
          <div className="col-span-2">
            <label className={LABEL} htmlFor="set-initial-url">
              Initial URL
            </label>
            <input
              id="set-initial-url"
              className={`${FIELD} mt-1`}
              value={draft.initial_url ?? ''}
              onChange={set('initial_url')}
            />
          </div>
          <div className="col-span-2">
            <label className={LABEL} htmlFor="set-profile">
              Browser profile path
            </label>
            <input
              id="set-profile"
              className={`${FIELD} mt-1`}
              placeholder="blank = fresh session"
              value={draft.profile_path ?? ''}
              onChange={set('profile_path')}
            />
          </div>
          <div className="col-span-2 flex flex-wrap gap-4 py-1">
            <label className="flex items-center gap-2 text-xs">
              <input type="checkbox" checked={draft.headless === 'true'} onChange={setBool('headless')} />
              Headless browser
            </label>
            <label className="flex items-center gap-2 text-xs">
              <input
                type="checkbox"
                checked={draft.highlight_mouse === 'true'}
                onChange={setBool('highlight_mouse')}
              />
              Highlight mouse
            </label>
          </div>
          {draft.env === 'browserbase' && (
            <>
              <div className="col-span-2">
                <label className={LABEL} htmlFor="set-bb-key">
                  Browserbase API key {secrets.browserbase_api_key ? '(set — leave blank to keep)' : '(not set)'}
                </label>
                <input
                  id="set-bb-key"
                  type="password"
                  autoComplete="off"
                  className={`${FIELD} mt-1`}
                  placeholder={secrets.browserbase_api_key ? '••••••••' : ''}
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                />
              </div>
              <div className="col-span-2">
                <label className={LABEL} htmlFor="set-bb-project">
                  Browserbase project ID
                </label>
                <input
                  id="set-bb-project"
                  className={`${FIELD} mt-1`}
                  value={draft.browserbase_project_id ?? ''}
                  onChange={set('browserbase_project_id')}
                />
              </div>
            </>
          )}
        </div>
      )}

      {tab === 'windows' && (
        <div className="space-y-3">
          <div className="rounded-md border border-border p-3">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <span className="text-xs font-medium">Windows Automation (CUA)</span>
                <p className="text-[11px] text-muted-foreground">
                  UIA accessibility tree first, safe system controls, and permission-gated vision fallback.
                </p>
              </div>
              <label className="flex items-center gap-2 text-xs">
                <input
                  type="checkbox"
                  checked={draft.windows_automation_enabled !== 'false'}
                  onChange={setBool('windows_automation_enabled')}
                />
                Enabled
              </label>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className={LABEL} htmlFor="set-win-vision">
                  Screen vision fallback permission
                </label>
                <select
                  id="set-win-vision"
                  className={`${FIELD} mt-1`}
                  value={draft.windows_vision_permission ?? 'ask'}
                  onChange={set('windows_vision_permission')}
                >
                  <option value="ask">Ask permission first (Tree-first)</option>
                  <option value="never">Never (Accessibility tree only)</option>
                  <option value="always">Always allow fallback</option>
                </select>
              </div>
              <div>
                <label className={LABEL} htmlFor="set-win-scope">
                  Default screenshot scope
                </label>
                <select
                  id="set-win-scope"
                  className={`${FIELD} mt-1`}
                  value={draft.windows_capture_scope ?? 'window'}
                  onChange={set('windows_capture_scope')}
                >
                  <option value="window">Target window only (no ATLAS overlay)</option>
                  <option value="desktop">Full desktop screenshots</option>
                </select>
              </div>
            </div>
          </div>
          <div>
            <label className={LABEL} htmlFor="set-sandbox-mount">
              Linux OpenShell sandbox mount (when running on Linux)
            </label>
            <input
              id="set-sandbox-mount"
              className={`${FIELD} mt-1`}
              placeholder="leave blank to use project folder"
              value={draft.sandbox_mount ?? ''}
              onChange={set('sandbox_mount')}
            />
          </div>
          <label
            className="flex items-center gap-2 text-xs"
            title="Runs shell commands on this machine when OpenShell is unavailable. No sandbox."
          >
            <input
              type="checkbox"
              checked={draft.allow_local_shell === 'true'}
              onChange={setBool('allow_local_shell')}
            />
            Allow local shell fallback (no sandbox)
          </label>
        </div>
      )}

      {tab === 'agent' && (
        <div className="space-y-3">
          <div className="rounded-md border border-amber-500/40 bg-amber-500/5 p-3">
            <label className="flex items-start justify-between gap-4 text-xs">
              <span>
                <span className="font-medium">Bypass all permissions</span>
                <p className="mt-1 text-[11px] text-muted-foreground">
                  The agent runs risky actions without asking: clicks, shell commands, file changes,
                  and screen vision. Only enable this when you trust every task you give it.
                </p>
              </span>
              <input
                type="checkbox"
                className="mt-0.5"
                checked={draft.bypass_permissions === 'true'}
                onChange={setBool('bypass_permissions')}
              />
            </label>
          </div>
        </div>
      )}

      {tab === 'voice' && (
        <div className="space-y-3 border-b border-border pb-4">
          <h2 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            Composer voice transcription (Mic button)
          </h2>

          <div>
            <label className={LABEL} htmlFor="set-voice-provider">
              Transcription provider
            </label>
            <select
              id="set-voice-provider"
              className={`${FIELD} mt-1`}
              value={draft.voice_provider ?? 'local'}
              onChange={set('voice_provider')}
            >
              <option value="local">Local — parakeet-tdt-0.6b-v3 (offline)</option>
              <option value="nvidia">NVIDIA NIM (cloud)</option>
              <option value="off">Off</option>
            </select>
          </div>

          {(draft.voice_provider ?? 'local') === 'local' && (
            <div className="rounded-md border border-border bg-background/40 p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-muted-foreground">
                  {voice?.downloaded
                    ? 'Model downloaded — works offline.'
                    : voice?.state === 'downloading'
                      ? `Downloading… ${Math.round((voice.bytes ?? 0) / 1e6)} MB`
                      : voice?.state === 'loading'
                        ? 'Loading model…'
                        : 'Model not downloaded yet (~670 MB).'}
                </span>
                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => window.agent.send({ type: 'voice_prepare' })}
                  disabled={voice?.state === 'downloading' || voice?.state === 'loading'}
                >
                  {voice?.downloaded ? 'Reload model' : 'Download model'}
                </Button>
              </div>
              {voice?.state === 'error' && (
                <p className="mt-2 text-destructive">{voice.text}</p>
              )}
            </div>
          )}

          {(draft.voice_provider ?? 'local') === 'nvidia' && (
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className={LABEL} htmlFor="set-nvidia-voice-key">
                  NVIDIA API key{' '}
                  {secrets.nvidia_api_key ? '(set — leave blank to keep)' : '(not set)'}
                </label>
                <input
                  id="set-nvidia-voice-key"
                  type="password"
                  autoComplete="off"
                  className={`${FIELD} mt-1`}
                  placeholder={secrets.nvidia_api_key ? '••••••••' : ''}
                  value={voiceKey}
                  onChange={(e) => setVoiceKey(e.target.value)}
                />
              </div>
              <div>
                <label className={LABEL} htmlFor="set-nvidia-voice-model">
                  NIM transcription model
                </label>
                <input
                  id="set-nvidia-voice-model"
                  className={`${FIELD} mt-1`}
                  placeholder="nvidia/parakeet-tdt-0.6b-v2"
                  value={draft.nvidia_voice_model ?? ''}
                  onChange={set('nvidia_voice_model')}
                />
              </div>
            </div>
          )}
        </div>
      )}

      <div className="flex items-center gap-3 pt-1">
        <Button size="sm" onClick={save}>
          Save settings
        </Button>
        {savedNote && (
          <p className={`text-xs ${savedNote.ok ? 'text-emerald-400' : 'text-destructive'}`}>
            {savedNote.text}
          </p>
        )}
      </div>
      <p className="text-[11px] text-muted-foreground">
        Saved settings are stored locally and override your .env file. Model, browser, and session
        changes apply after pressing New chat.
      </p>
    </section>
  )
}

/** Voice pipeline section: Push-to-Talk STT (Groq Whisper / Gemini) & TTS (Azure / Browser). */
function VoiceSettings({
  values,
  secrets,
  savedNote,
}: {
  values: Record<string, unknown> | null
  secrets: Record<string, boolean>
  savedNote: { ok: boolean; text: string } | null
}) {
  const [draft, setDraft] = useState<Record<string, string>>({})
  const [groqKey, setGroqKey] = useState('')
  const [azureKey, setAzureKey] = useState('')
  const [googleKey, setGoogleKey] = useState('')

  useEffect(() => {
    if (!values) return
    const next: Record<string, string> = {}
    for (const [key, value] of Object.entries(values)) {
      next[key] = value === null || value === undefined ? '' : String(value)
    }
    setDraft(next)
    setGroqKey('')
    setAzureKey('')
    setGoogleKey('')
  }, [values])

  const set = (key: string) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setDraft({ ...draft, [key]: e.target.value })
  const setBool = (key: string) => (e: React.ChangeEvent<HTMLInputElement>) =>
    setDraft({ ...draft, [key]: e.target.checked ? 'true' : 'false' })

  const saveVoice = () => {
    const patch: Record<string, unknown> = { ...draft }
    if (groqKey.trim()) patch.groq_api_key = groqKey
    if (azureKey.trim()) patch.azure_speech_key = azureKey
    if (googleKey.trim()) patch.google_api_key = googleKey
    window.agent.send({ type: 'voice_settings_set', patch })
    setGroqKey('')
    setAzureKey('')
    setGoogleKey('')
  }

  return (
    <section className="space-y-3">
      <div className="flex items-center justify-between">
        <h2 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          Voice pipeline (Ctrl + Space Push-to-Talk)
        </h2>
        <label className="flex items-center gap-2 text-xs">
          <input
            type="checkbox"
            checked={draft.voice_enabled !== 'false'}
            onChange={setBool('voice_enabled')}
          />
          Enabled
        </label>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div>
          <label className={LABEL} htmlFor="set-ptt-mode">
            Push-to-Talk mode
          </label>
          <select
            id="set-ptt-mode"
            className={`${FIELD} mt-1`}
            value={draft.ptt_mode ?? 'hold'}
            onChange={set('ptt_mode')}
          >
            <option value="hold">Hold Ctrl + Space (release to send)</option>
            <option value="toggle">Press Ctrl + Space to start / stop</option>
          </select>
        </div>
        <div className="flex items-end pb-2">
          <label className="flex items-center gap-2 text-xs">
            <input
              type="checkbox"
              checked={draft.global_ptt_enabled !== 'false'}
              onChange={setBool('global_ptt_enabled')}
            />
            Global Ctrl + Space when unfocused (with HUD)
          </label>
        </div>
        <div>
          <label className={LABEL} htmlFor="set-stt-provider">
            Speech-to-Text (STT)
          </label>
          <select
            id="set-stt-provider"
            className={`${FIELD} mt-1`}
            value={draft.stt_provider ?? 'auto'}
            onChange={set('stt_provider')}
          >
            <option value="auto">Auto (Groq Whisper → Gemini)</option>
            <option value="groq">Groq Whisper</option>
            <option value="gemini">Google Gemini Audio</option>
          </select>
        </div>
        <div>
          <label className={LABEL} htmlFor="set-groq-model">
            Groq Whisper model
          </label>
          <input
            id="set-groq-model"
            className={`${FIELD} mt-1`}
            value={draft.groq_model ?? 'whisper-large-v3-turbo'}
            onChange={set('groq_model')}
          />
        </div>
        <div>
          <label className={LABEL} htmlFor="set-tts-provider">
            Text-to-Speech (TTS)
          </label>
          <select
            id="set-tts-provider"
            className={`${FIELD} mt-1`}
            value={draft.tts_provider ?? 'auto'}
            onChange={set('tts_provider')}
          >
            <option value="auto">Auto (Azure Neural → Browser)</option>
            <option value="azure">Azure Neural TTS</option>
            <option value="browser">Browser Speech Synthesis</option>
            <option value="off">Off (Transcript only)</option>
          </select>
        </div>
        <div>
          <label className={LABEL} htmlFor="set-azure-region">
            Azure region
          </label>
          <input
            id="set-azure-region"
            className={`${FIELD} mt-1`}
            placeholder="eastus"
            value={draft.azure_speech_region ?? 'eastus'}
            onChange={set('azure_speech_region')}
          />
        </div>
        <div className="col-span-2">
          <label className={LABEL} htmlFor="set-azure-voice">
            Azure Neural voice
          </label>
          <input
            id="set-azure-voice"
            className={`${FIELD} mt-1`}
            placeholder="en-US-JennyMultilingualNeural"
            value={draft.azure_voice_name ?? 'en-US-JennyMultilingualNeural'}
            onChange={set('azure_voice_name')}
          />
        </div>
        <div className="col-span-2">
          <label className={LABEL} htmlFor="set-groq-key">
            Groq API key {secrets.groq_api_key ? '(set — leave blank to keep)' : '(not set)'}
          </label>
          <input
            id="set-groq-key"
            type="password"
            autoComplete="off"
            className={`${FIELD} mt-1`}
            placeholder={secrets.groq_api_key ? '••••••••' : 'gsk_...'}
            value={groqKey}
            onChange={(e) => setGroqKey(e.target.value)}
          />
        </div>
        <div className="col-span-2">
          <label className={LABEL} htmlFor="set-azure-key">
            Azure Speech key {secrets.azure_speech_key ? '(set — leave blank to keep)' : '(optional — falls back to Browser TTS)'}
          </label>
          <input
            id="set-azure-key"
            type="password"
            autoComplete="off"
            className={`${FIELD} mt-1`}
            placeholder={secrets.azure_speech_key ? '••••••••' : ''}
            value={azureKey}
            onChange={(e) => setAzureKey(e.target.value)}
          />
        </div>
        <div className="col-span-2">
          <label className={LABEL} htmlFor="set-google-key">
            Google Gemini API key {secrets.google_api_key ? '(set — leave blank to keep)' : '(optional STT fallback)'}
          </label>
          <input
            id="set-google-key"
            type="password"
            autoComplete="off"
            className={`${FIELD} mt-1`}
            placeholder={secrets.google_api_key ? '••••••••' : 'AIza...'}
            value={googleKey}
            onChange={(e) => setGoogleKey(e.target.value)}
          />
        </div>
      </div>

      <Button size="sm" onClick={saveVoice}>
        Save voice settings
      </Button>
      {savedNote && (
        <p className={`text-xs ${savedNote.ok ? 'text-emerald-400' : 'text-destructive'}`}>
          {savedNote.text}
        </p>
      )}
    </section>
  )
}

/** Settings dialog: clean tabbed organization across Models, Browser, Windows, Voice, and Database. */
export function SettingsDialog({
  open,
  onOpenChange,
  db,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  db: { state: string; message: string; config: Partial<DbConfigPublic> }
}) {
  const [activeTab, setActiveTab] = useState<SettingsTab>('models')
  const [changing, setChanging] = useState(false)
  const [fields, setFields] = useState<Fields>(() => toFields(db.config))
  const result = useDbResult()
  const { note, fallback, copy } = useSchemaCopy()
  const [values, setValues] = useState<Record<string, unknown> | null>(null)
  const [secrets, setSecrets] = useState<Record<string, boolean>>({})
  const [providerSecrets, setProviderSecrets] = useState<Record<string, boolean>>({})
  const [catalog, setCatalog] = useState<Record<string, CatalogEntry>>({})
  const [saved, setSaved] = useState<{ ok: boolean; text: string } | null>(null)
  const [voiceValues, setVoiceValues] = useState<Record<string, unknown> | null>(null)
  const [voiceSecrets, setVoiceSecrets] = useState<Record<string, boolean>>({})
  const [voiceSaved, setVoiceSaved] = useState<{ ok: boolean; text: string } | null>(null)

  const requestModels = (
    provider: string,
    refresh = false,
    extra?: { endpointUrl?: string; apiKey?: string },
  ) => {
    setCatalog((prev) => ({
      ...prev,
      [provider]: {
        models: prev[provider]?.models ?? [],
        loading: true,
        error: null,
      },
    }))
    window.agent.send({
      type: 'models_list',
      provider,
      refresh,
      ...(extra?.endpointUrl !== undefined ? { endpoint_url: extra.endpointUrl } : {}),
      ...(extra?.apiKey !== undefined ? { api_key: extra.apiKey } : {}),
    })
  }

  useEffect(() => {
    if (!changing) setFields(toFields(db.config))
  }, [db.config, changing])

  useEffect(
    () =>
      window.agent.onEvent((event) => {
        if (event.type === 'settings') {
          setValues(event.settings)
          setSecrets(event.secrets)
          if (event.provider_secrets) setProviderSecrets(event.provider_secrets)
          const pProv = String(event.settings.planner_provider ?? 'openrouter')
          const eProv = String(event.settings.executor_provider ?? 'ollama')
          const customEndpoint = String(event.settings.custom_endpoint_url ?? '')
          window.agent.send({
            type: 'models_list',
            provider: pProv,
            refresh: false,
            ...(pProv === 'custom' ? { endpoint_url: customEndpoint } : {}),
          })
          if (eProv !== pProv) {
            window.agent.send({
              type: 'models_list',
              provider: eProv,
              refresh: false,
              ...(eProv === 'custom' ? { endpoint_url: customEndpoint } : {}),
            })
          }
        } else if (event.type === 'models') {
          setCatalog((prev) => ({
            ...prev,
            [event.provider]: {
              models: event.models,
              loading: false,
              error: event.error ?? null,
            },
          }))
        } else if (event.type === 'settings_saved') {
          setSaved({ ok: event.ok, text: event.text })
        } else if (event.type === 'voice_settings') {
          setVoiceValues(event.config)
          setVoiceSecrets(event.secrets)
        } else if (event.type === 'voice_settings_saved') {
          setVoiceSaved({ ok: event.ok, text: event.text })
        }
      }),
    [],
  )

  // Ask for the current settings each time the dialog opens.
  useEffect(() => {
    if (open) {
      window.agent.send({ type: 'settings_get' })
      window.agent.send({ type: 'voice_settings_get' })
    }
  }, [open])

  const rows: Array<[string, string]> = [
    [
      'Connection status',
      db.state === 'connected' ? 'Connected' : db.state === 'error' ? 'Error' : 'Not configured',
    ],
    ['Host', db.config.host || '—'],
    ['Port', db.config.port ? String(db.config.port) : '—'],
    ['Database name', db.config.database || '—'],
    ['Username', db.config.username || '—'],
  ]

  const tabs: Array<{ id: SettingsTab; label: string; icon: typeof Cpu }> = [
    { id: 'models', label: 'Models', icon: Cpu },
    { id: 'browser', label: 'Browser', icon: Globe },
    { id: 'windows', label: 'Windows', icon: Monitor },
    { id: 'agent', label: 'Agent', icon: ShieldAlert },
    { id: 'voice', label: 'Voice', icon: Mic },
    { id: 'database', label: 'Database', icon: Database },
  ]

  const isAppTab = activeTab !== 'database'

  return (
    <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <DialogPrimitive.Portal>
        <DialogPrimitive.Overlay className="dialog-overlay-anim fixed inset-0 z-50 bg-black/70 backdrop-blur-[1px]" />
        <DialogPrimitive.Content className="dialog-anim fixed left-1/2 top-1/2 z-50 flex max-h-[88vh] w-[min(94vw,40rem)] -translate-x-1/2 -translate-y-1/2 flex-col overflow-hidden rounded-xl border border-border bg-surface text-foreground shadow-[0_8px_24px_-4px_rgba(0,0,0,0.6)]">
          <div className="flex items-center justify-between border-b border-border px-5 py-3.5">
            <div>
              <DialogPrimitive.Title className="label-caps text-foreground">Settings</DialogPrimitive.Title>
              <DialogPrimitive.Description className="text-xs text-muted-foreground">
                Configure models, browser perception, Windows Automation, voice, and database
              </DialogPrimitive.Description>
            </div>
            <DialogPrimitive.Close asChild>
              <Button variant="ghost" size="icon" aria-label="Close settings">
                <X className="size-4" />
              </Button>
            </DialogPrimitive.Close>
          </div>

          <div className="flex flex-wrap gap-1 border-b border-border bg-muted/20 px-4 py-2">
            {tabs.map(({ id, label, icon: Icon }) => {
              const active = activeTab === id
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveTab(id)}
                  className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                    active
                      ? 'bg-background text-foreground shadow-sm ring-1 ring-border'
                      : 'text-muted-foreground hover:bg-muted/50 hover:text-foreground'
                  }`}
                >
                  <Icon className="size-3.5" />
                  {label}
                </button>
              )
            })}
          </div>

          <div className="min-h-0 flex-1 overflow-y-auto p-5">
            <div className={isAppTab ? 'block' : 'hidden'}>
              <AppSettings
                tab={activeTab === 'database' ? 'models' : activeTab}
                values={values}
                secrets={secrets}
                providerSecrets={providerSecrets}
                catalog={catalog}
                savedNote={saved}
                onRequestModels={requestModels}
              />
            </div>

            <div className={activeTab === 'voice' ? 'mt-4 block' : 'hidden'}>
              <VoiceSettings values={voiceValues} secrets={voiceSecrets} savedNote={voiceSaved} />
            </div>

            {activeTab === 'database' && (
              <section className="space-y-4">
                <h2 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  PostgreSQL connection
                </h2>
                <dl className="space-y-1.5 rounded-md border border-border p-3">
                  {rows.map(([label, value]) => (
                    <div key={label} className="flex items-center justify-between gap-4 text-xs">
                      <dt className="text-muted-foreground">{label}</dt>
                      <dd className="font-medium">{value}</dd>
                    </div>
                  ))}
                </dl>
                {db.message && <p className="text-xs text-muted-foreground">{db.message}</p>}

                {!changing ? (
                  <div className="flex flex-wrap gap-2">
                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() =>
                        window.agent.send({
                          type: 'db_test',
                          config: {
                            host: db.config.host,
                            port: db.config.port,
                            database: db.config.database,
                            username: db.config.username,
                          },
                        })
                      }
                    >
                      Test Connection
                    </Button>
                    <Button variant="outline" size="sm" onClick={() => setChanging(true)}>
                      Change Database Connection
                    </Button>
                    <Button variant="outline" size="sm" onClick={copy}>
                      Copy SQL Schema
                    </Button>
                  </div>
                ) : (
                  <div className="space-y-3 border-t border-border pt-3">
                    <FieldsForm fields={fields} setFields={setFields} />
                    <div className="flex flex-wrap gap-2">
                      <Button variant="outline" size="sm" onClick={copy}>
                        Copy SQL Schema
                      </Button>
                      <Button
                        variant="secondary"
                        size="sm"
                        onClick={() => window.agent.send({ type: 'db_test', config: toInput(fields) })}
                      >
                        Test Connection
                      </Button>
                      <Button
                        size="sm"
                        onClick={() => window.agent.send({ type: 'db_connect', config: toInput(fields) })}
                      >
                        Connect
                      </Button>
                      <Button variant="ghost" size="sm" onClick={() => setChanging(false)}>
                        Cancel
                      </Button>
                    </div>
                    <p className="text-xs text-muted-foreground">
                      Connecting replaces the saved settings only after it succeeds. The previous
                      database is left untouched.
                    </p>
                  </div>
                )}

                <Status result={result} note={note} />
                {fallback && <SchemaFallback sql={fallback} />}
              </section>
            )}
          </div>
        </DialogPrimitive.Content>
      </DialogPrimitive.Portal>
    </DialogPrimitive.Root>
  )
}