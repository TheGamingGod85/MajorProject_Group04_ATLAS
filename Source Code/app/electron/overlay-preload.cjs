const { contextBridge, ipcRenderer } = require('electron')

contextBridge.exposeInMainWorld('atlasOverlay', {
  onState: (cb) => {
    const listener = (_event, data) => cb(data)
    ipcRenderer.on('overlay-state', listener)
    return () => ipcRenderer.removeListener('overlay-state', listener)
  },
})
