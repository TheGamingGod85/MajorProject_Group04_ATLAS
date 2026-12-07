const { contextBridge, ipcRenderer } = require('electron')

contextBridge.exposeInMainWorld('agent', {
  send: (msg) => ipcRenderer.send('agent-send', msg),
  notifyOverlay: (payload) => ipcRenderer.send('voice-overlay', payload),
  onEvent: (cb) => {
    const listener = (_event, data) => cb(data)
    ipcRenderer.on('agent-event', listener)
    return () => ipcRenderer.removeListener('agent-event', listener)
  },
})
