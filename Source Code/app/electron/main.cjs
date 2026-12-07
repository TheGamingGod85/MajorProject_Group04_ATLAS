// Electron main process: spawns the Python agent bridge and wires IPC.
const { app, BrowserWindow, globalShortcut, ipcMain, screen, session, shell } = require('electron')
const { spawn } = require('node:child_process')
const path = require('node:path')

// Splash video must autoplay with sound before any user gesture.
app.commandLine.appendSwitch('autoplay-policy', 'no-user-gesture-required')

// Taskbar identity on Windows. Packaged only: electron-builder registers this
// id on the Start-menu shortcut. In dev there is no such shortcut, and Windows
// falls back to electron.exe's own icon for an unregistered id.
if (process.platform === 'win32' && app.isPackaged) {
  app.setAppUserModelId('com.atlas.browser-agent')
}

const REPO_ROOT = path.join(__dirname, '..', '..')

let win = null
let overlayWin = null
let py = null
let pttRecordingActive = false
let voiceConfig = {
  voice_enabled: true,
  global_ptt_enabled: true,
  ptt_mode: 'hold',
}

function send(obj) {
  // A screencast frame is a few hundred KB of base64 JPEG. Stringifying one per
  // event, at frame rate, was the single largest cost in this process.
  if (process.env.ATLAS_DEBUG) {
    console.log('[bridge -> renderer]', JSON.stringify(obj))
  }
  if (win && !win.isDestroyed()) win.webContents.send('agent-event', obj)
}

function startBridge() {
  if (app.isPackaged) {
    // Frozen bridge shipped in resources/bridge/. cwd is the writable
    // per-user data dir — drop a .env or memory/ there to override defaults.
    const exe = process.platform === 'win32' ? 'major-bridge.exe' : 'major-bridge'
    py = spawn(path.join(process.resourcesPath, 'bridge', exe), [], {
      cwd: app.getPath('userData'),
      env: {
        ...process.env,
        PLAYWRIGHT_BROWSERS_PATH: path.join(process.resourcesPath, 'browsers'),
      },
      windowsHide: true,
    })
  } else {
    py = spawn('uv', ['run', 'python', '-m', 'major_browser_agent.bridge'], {
      cwd: REPO_ROOT,
      windowsHide: true,
    })
  }

  let buf = ''
  py.stdout.on('data', (chunk) => {
    buf += chunk.toString('utf8')
    let idx
    while ((idx = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, idx).trim()
      buf = buf.slice(idx + 1)
      if (!line) continue
      try {
        const evt = JSON.parse(line)
        if (evt && evt.type === 'ptt_release') {
          pttRecordingActive = false
          send({ type: evt.cancelled ? 'ptt_cancel' : 'ptt_stop' })
          continue
        }
        if (evt && evt.type === 'voice_settings' && evt.config) {
          const c = evt.config
          voiceConfig = {
            voice_enabled: c.voice_enabled !== false,
            global_ptt_enabled: c.global_ptt_enabled !== false,
            ptt_mode: c.ptt_mode === 'toggle' ? 'toggle' : 'hold',
          }
          syncGlobalShortcut()
        }
        send(evt)
      } catch {
        // partial/invalid line — ignore
      }
    }
  })

  // Agent logs (rich spinners, plan output) stay in the launching terminal.
  py.stderr.on('data', (d) => process.stderr.write(d))

  py.on('error', (err) => {
    py = null
    send({ type: 'error', text: `Could not start the agent bridge: ${err.message}` })
  })

  py.on('exit', (code) => {
    py = null
    send({ type: 'error', text: `Agent bridge exited (code ${code}). Restart the app.` })
  })
}

const OVERLAY_WIDTH = 260
const OVERLAY_HEIGHT = 92
const OVERLAY_BOTTOM_MARGIN = 28

function overlayBoundsForWorkArea(wa) {
  return {
    x: Math.round(wa.x + (wa.width - OVERLAY_WIDTH) / 2),
    y: Math.round(wa.y + wa.height - OVERLAY_HEIGHT - OVERLAY_BOTTOM_MARGIN),
  }
}

function createOverlayWindow() {
  if (overlayWin && !overlayWin.isDestroyed()) return overlayWin
  const pt = screen.getCursorScreenPoint()
  const display = screen.getDisplayNearestPoint(pt)
  const pos = overlayBoundsForWorkArea(display.workArea)
  overlayWin = new BrowserWindow({
    width: OVERLAY_WIDTH,
    height: OVERLAY_HEIGHT,
    x: pos.x,
    y: pos.y,
    frame: false,
    transparent: true,
    alwaysOnTop: true,
    skipTaskbar: true,
    focusable: false,
    resizable: false,
    show: false,
    hasShadow: false,
    webPreferences: {
      preload: path.join(__dirname, 'overlay-preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false,
    },
  })
  overlayWin.setIgnoreMouseEvents(true)
  overlayWin.setAlwaysOnTop(true, 'screen-saver')
  overlayWin.loadFile(path.join(__dirname, 'overlay.html'))
  return overlayWin
}

function showCenteredOverlay(payload) {
  const ov = createOverlayWindow()
  if (!ov || ov.isDestroyed()) return
  const pt = screen.getCursorScreenPoint()
  const pos = overlayBoundsForWorkArea(screen.getDisplayNearestPoint(pt).workArea)
  ov.setPosition(pos.x, pos.y)
  ov.webContents.send('overlay-state', payload)
  if (!ov.isVisible()) ov.showInactive()
}

function hideOverlay() {
  if (overlayWin && !overlayWin.isDestroyed() && overlayWin.isVisible()) {
    overlayWin.hide()
  }
}

function handleGlobalPttTrigger() {
  if (!win || win.isDestroyed() || !voiceConfig.voice_enabled) return
  if (voiceConfig.ptt_mode === 'toggle') {
    if (pttRecordingActive) {
      pttRecordingActive = false
      send({ type: 'ptt_stop' })
    } else {
      pttRecordingActive = true
      send({ type: 'ptt_start', source: 'global' })
    }
    return
  }
  // Hold-and-release mode: start recording and ask Python bridge to watch Ctrl+Space release.
  if (pttRecordingActive) return
  pttRecordingActive = true
  send({ type: 'ptt_start', source: 'global' })
  if (py && py.stdin.writable) {
    py.stdin.write(JSON.stringify({ type: 'ptt_watch_release' }) + '\n')
  }
}

function syncGlobalShortcut() {
  if (!app.isReady()) return
  try {
    globalShortcut.unregisterAll()
  } catch {
    // ignore
  }
  if (!voiceConfig.voice_enabled || !voiceConfig.global_ptt_enabled) {
    send({ type: 'ptt_global_status', registered: false })
    return
  }
  const ok = globalShortcut.register('CommandOrControl+Space', handleGlobalPttTrigger)
  send({ type: 'ptt_global_status', registered: Boolean(ok) })
}

function createWindow() {
  // Window/taskbar icon. In dev it lives in the repo; the packaged build ships
  // both formats under resources/static (see package.json extraResources).
  const iconDir = app.isPackaged
    ? path.join(process.resourcesPath, 'static')
    : path.join(REPO_ROOT, 'static')
  const iconPath = path.join(iconDir, process.platform === 'win32' ? 'icon.ico' : 'icon.png')
  win = new BrowserWindow({
    width: 980,
    height: 740,
    // Three panes plus a 56 px header do not fit below this: the chat column
    // would be narrower than its own chrome.
    minWidth: 900,
    minHeight: 600,
    title: 'ATLAS',
    icon: iconPath,
    backgroundColor: '#0d0e15',
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false,
    },
  })
  // The constructor option alone is unreliable on Windows when a custom
  // AppUserModelID is in play; setting it again is cheap and idempotent.
  win.setIcon(iconPath)
  // Chat replies are Markdown, so they contain links. Open those in the real
  // browser instead of a second Electron window with the preload bridge attached.
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) shell.openExternal(url)
    return { action: 'deny' }
  })
  win.loadFile(path.join(__dirname, '..', 'dist', 'index.html'))
  win.on('closed', () => {
    if (overlayWin && !overlayWin.isDestroyed()) overlayWin.destroy()
    overlayWin = null
    win = null
  })
}

ipcMain.on('agent-send', (_event, msg) => {
  if (py && py.stdin.writable) py.stdin.write(JSON.stringify(msg) + '\n')
})

ipcMain.on('voice-overlay', (_event, payload) => {
  const st = payload?.state || 'idle'
  if (st === 'recording' || st === 'transcribing') {
    if (st === 'transcribing') pttRecordingActive = false
    const unfocused = !win || win.isDestroyed() || !win.isFocused() || win.isMinimized()
    if (unfocused || payload?.forceOverlay) {
      showCenteredOverlay({ ...payload, pttMode: voiceConfig.ptt_mode })
    } else {
      hideOverlay()
    }
  } else {
    pttRecordingActive = false
    if (py && py.stdin.writable) {
      py.stdin.write(JSON.stringify({ type: 'ptt_stop_watch' }) + '\n')
    }
    hideOverlay()
  }
})

app.whenReady().then(() => {
  // Allow microphone capture (getUserMedia) for Ctrl+Space push-to-talk.
  session.defaultSession.setPermissionCheckHandler((_wc, permission) => {
    return permission === 'media' || permission === 'audioCapture'
  })
  session.defaultSession.setPermissionRequestHandler((_wc, permission, callback) => {
    callback(permission === 'media' || permission === 'audioCapture')
  })
  startBridge()
  createWindow()
  createOverlayWindow()
  syncGlobalShortcut()
})

app.on('window-all-closed', () => app.quit())

app.on('will-quit', () => {
  try {
    globalShortcut.unregisterAll()
  } catch {
    // ignore
  }
  if (py) {
    try {
      py.stdin.write('{"type":"exit"}\n')
    } catch {
      // bridge already gone
    }
    py.kill()
  }
})
