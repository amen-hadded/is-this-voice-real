// Runs on the browser's audio thread: mixes the channels and hands over 2048 samples at a time.
registerProcessor('capture', class extends AudioWorkletProcessor {
  block = new Float32Array(2048);
  filled = 0;

  process([channels]) {
    for (let i = 0; i < (channels[0]?.length ?? 0); i++) {
      let sum = 0;
      for (const channel of channels) sum += channel[i];
      this.block[this.filled++] = sum / channels.length;
      if (this.filled === this.block.length) {
        this.port.postMessage(this.block, [this.block.buffer]);
        this.block = new Float32Array(2048);
        this.filled = 0;
      }
    }
    return true;
  }
});
