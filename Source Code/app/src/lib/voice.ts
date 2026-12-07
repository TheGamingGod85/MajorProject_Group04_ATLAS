/** Microphone capture and conversion to the bridge's 16 kHz mono PCM16. */

const SAMPLE_RATE = 16_000

export type Recording = {
  /** Resolves with the recorded blob once the encoder has flushed. */
  stop: () => Promise<Blob>
  cancel: () => void
}

export async function startRecording(): Promise<Recording> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
  const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
    ? 'audio/webm;codecs=opus'
    : 'audio/webm'
  const recorder = new MediaRecorder(stream, { mimeType })
  const chunks: Blob[] = []
  recorder.ondataavailable = (event) => {
    if (event.data.size > 0) chunks.push(event.data)
  }
  recorder.start()

  const release = () => stream.getTracks().forEach((track) => track.stop())

  return {
    stop: () =>
      new Promise((resolve, reject) => {
        recorder.onstop = () => {
          release()
          resolve(new Blob(chunks, { type: mimeType }))
        }
        recorder.onerror = () => {
          release()
          reject(new Error('Recording failed.'))
        }
        recorder.stop()
      }),
    cancel: () => {
      recorder.onstop = null
      try {
        recorder.stop()
      } catch {
        // already stopped
      }
      release()
    },
  }
}

/** Decode the recording, resample to 16 kHz, and return base64 PCM16. */
export async function encodePcm16(blob: Blob): Promise<string> {
  const decoded = await new OfflineAudioContext(1, 1, SAMPLE_RATE).decodeAudioData(
    await blob.arrayBuffer(),
  )
  const samples = decoded.getChannelData(0)
  // Int16Array is little-endian on every platform Electron ships on.
  const pcm = new Int16Array(samples.length)
  for (let i = 0; i < samples.length; i++) {
    const sample = Math.max(-1, Math.min(1, samples[i]))
    pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff
  }
  const bytes = new Uint8Array(pcm.buffer)
  let binary = ''
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  }
  return btoa(binary)
}

/** Append a transcript to whatever the user already typed. */
export function mergeDraft(current: string, text: string): string {
  const draft = current.trim()
  return draft ? `${draft} ${text.trim()}` : text.trim()
}
