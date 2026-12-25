// Live sound: from the microphone or the computer to the program, as raw samples.

// Browsers clean up voices by default, and a cleaned voice is harder to judge (docs/REPORT.md, section 6).
const RAW = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };

export class Problem extends Error {}

export async function openMicrophone(deviceId) {
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: { ...RAW, ...(deviceId && { deviceId: { exact: deviceId } }) } });
  } catch (error) {
    const reasons = { NotFoundError: 'missing', OverconstrainedError: 'missing', NotReadableError: 'busy' };
    throw new Problem(reasons[error.name] ?? 'refused');
  }
}

export async function openComputerSound() {
  if (!navigator.mediaDevices.getDisplayMedia) throw new Problem('unsupported');
  let stream;
  try {
    // browsers only share sound together with a picture; the picture is ignored
    stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 1 }, audio: RAW, systemAudio: 'include' });
  } catch (error) {
    throw new Problem(error.name === 'NotSupportedError' ? 'unsupported' : 'refused');
  }
  if (!stream.getAudioTracks().length) {
    stream.getTracks().forEach(track => track.stop());
    throw new Problem('silent');
  }
  return stream;
}

export async function microphones() {
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices.filter(device => device.kind === 'audioinput' && device.deviceId);
}

/** Sends a stream to the program. `onSound` gets the raw blocks, `onMessage` the answers, `onEnd` the reason it stopped.
 * With a name in `learn`, the machine that speaks is learnt under this name: see lessons.py. */
export class LiveConnection {
  static async open(stream, { learn, onSound, onMessage, onEnd }) {
    const connection = new LiveConnection();
    connection.stream = stream;
    connection.onEnd = onEnd;
    connection.context = new AudioContext();
    try {
      await connection.context.audioWorklet.addModule('capture.js');
      connection.socket = await connect();
    } catch {
      connection.close();
      throw new Problem('lost');
    }
    const { context, socket } = connection;
    socket.send(JSON.stringify({ rate: context.sampleRate, ...(learn && { learn }) }));
    socket.onmessage = event => onMessage(JSON.parse(event.data));
    socket.onclose = () => connection.close('lost');

    const capture = new AudioWorkletNode(context, 'capture');
    capture.port.onmessage = ({ data }) => {
      if (socket.readyState !== WebSocket.OPEN) return;
      onSound(data, context.sampleRate);
      socket.send(data);
    };
    context.createMediaStreamSource(stream).connect(capture);
    capture.connect(context.destination); // stays silent, but a node must lead somewhere to be run
    stream.getAudioTracks()[0].onended = () => connection.close();
    await context.resume();
    return connection;
  }

  /** A machine starts to be learnt in the middle of what is heard. */
  learn(name) {
    this.socket.send(JSON.stringify({ learn: name }));
  }

  close(problem) {
    if (this.closed) return;
    this.closed = true;
    this.stream.getTracks().forEach(track => track.stop());
    this.socket?.close();
    this.context.close();
    this.onEnd(problem);
  }
}

function connect() {
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(`${location.origin.replace(/^http/, 'ws')}/api/live`);
    socket.onopen = () => resolve(socket);
    socket.onerror = reject;
  });
}

export const sixteenBits = block => Int16Array.from(block, value => 32767 * Math.max(-1, Math.min(1, value)));

/** A WAV file with one channel, from blocks of samples on 16 bits. */
export function wav(blocks, rate) {
  const bytes = blocks.reduce((sum, block) => sum + block.byteLength, 0);
  const header = new DataView(new ArrayBuffer(44));
  for (const [word, place] of [['RIFF', 0], ['WAVEfmt ', 8], ['data', 36]]) {
    [...word].forEach((letter, i) => header.setUint8(place + i, letter.charCodeAt(0)));
  }
  for (const [value, place] of [[36 + bytes, 4], [16, 16], [rate, 24], [2 * rate, 28], [bytes, 40]]) header.setUint32(place, value, true);
  for (const [value, place] of [[1, 20], [1, 22], [2, 32], [16, 34]]) header.setUint16(place, value, true);
  return new Blob([header, ...blocks], { type: 'audio/wav' });
}

/** Sends a file and passes on each answer as soon as it is ready. With a name in `learn`, the machine that speaks in it is learnt. */
export async function analyseRecording(file, onMessage, signal, learn) {
  const suffix = /\.[a-z0-9]{1,7}$/i.exec(file.name)?.[0] ?? '';
  let response;
  try {
    response = await fetch(`api/recording?${new URLSearchParams({ suffix, ...(learn && { learn }) })}`, { method: 'POST', body: file, signal });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new Problem('lost');
  }
  if (!response.ok) throw new Problem((await response.json().catch(() => ({}))).detail);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let text = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    const lines = (text + value).split('\n');
    text = lines.pop();
    lines.forEach(line => onMessage(JSON.parse(line)));
  }
}
