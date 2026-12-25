// The paper strip: the score above, the voice below, time running from left to right.

// Live, the strip begins with a short time, which makes the first answers easy to read, then reaches further and further back.
const FIRST_SECONDS = 20;
const LIVE_SECONDS = 60;
const NARROW_LIVE_SECONDS = 25;

export class Strip {
  constructor(canvas) {
    this.canvas = canvas;
    this.ink = canvas.getContext('2d');
    const style = getComputedStyle(document.documentElement);
    this.colours = Object.fromEntries(['paper', 'grid', 'line', 'ink', 'soft', 'real', 'unsure', 'synthetic', 'band']
      .map(name => [name, style.getPropertyValue(`--${name}`).trim()]));
    this.font = getComputedStyle(canvas).fontFamily;
  }

  /** Seconds shown, and where they fall on the canvas. */
  scale(sound) {
    const width = this.canvas.clientWidth;
    const narrow = width < 620;
    const left = narrow ? 76 : 100;
    const right = width - (narrow ? 14 : 26);
    const span = sound.duration ?? Math.min(Math.max(sound.time, FIRST_SECONDS), narrow ? NARROW_LIVE_SECONDS : LIVE_SECONDS);
    const end = sound.duration ?? sound.time; // live: the right edge is always the present
    return { left, right, start: end - span, end, x: time => right - (end - time) * (right - left) / span,
      time: at => Math.min(end, Math.max(end - span, end - (right - at) * span / (right - left))) };
  }

  draw(sound, limits, texts, { running, cursor }) {
    const { canvas, ink, colours } = this;
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    ink.setTransform(ratio, 0, 0, ratio, 0, 0);
    ink.clearRect(0, 0, width, height);

    const scale = this.scale(sound);
    const { left, right, x } = scale;
    const score = { top: 8, bottom: Math.round(height * 0.66) };
    const voice = { top: score.bottom + 14, bottom: height - 26 };
    // tanh: scores have no upper limit, the paper does
    const middle = (limits.real + limits.synthetic) / 2;
    const reach = limits.real - limits.synthetic;
    const y = value => (score.top + score.bottom) / 2 - Math.tanh((value - middle) / reach) * (score.bottom - score.top) / 2 * 0.98;

    for (const area of [score, voice]) {
      ink.fillStyle = colours.paper;
      ink.fillRect(left, area.top, right - left, area.bottom - area.top);
    }
    this.times(scale, [score, voice], height, sound.duration === undefined && (running ? texts.now : clock(sound.time)));
    const [probable, doubtful] = limits.maybe ?? [limits.real, limits.synthetic];
    this.unsureBand(left, right, y(probable), y(doubtful));
    ink.fillStyle = colours.unsure;
    for (const limit of [limits.real, limits.synthetic]) ink.fillRect(left, Math.round(y(limit)), right - left, 1);
    this.names(left, score, voice, y, limits, texts);

    ink.save();
    ink.beginPath();
    ink.rect(left, 0, right - left, height);
    ink.clip();
    this.voice(sound, scale, voice);
    this.scores(sound, scale, y);
    ink.restore();

    ink.strokeStyle = colours.line;
    ink.lineWidth = 1;
    for (const area of [score, voice]) ink.strokeRect(left + 0.5, area.top + 0.5, right - left - 1, area.bottom - area.top - 1);

    const last = sound.readings.at(-1);
    if (sound.duration === undefined && last?.average != null) this.pen(right, y(last.average), colours[last.leans ?? last.verdict] ?? colours.ink);
    if (cursor !== undefined) {
      ink.fillStyle = colours.ink;
      ink.fillRect(Math.round(x(cursor)) - 1, score.top, 2, voice.bottom - score.top);
    }
  }

  times({ start, end, x }, areas, height, endName) {
    const { ink, colours } = this;
    const perSecond = x(1) - x(0);
    const step = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800].find(seconds => seconds * perSecond >= 9) ?? 3600;
    const named = [5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600].find(seconds => seconds >= step && seconds * perSecond >= 58) ?? 7200;
    ink.font = `12px ${this.font}`;
    ink.textAlign = 'center';
    ink.textBaseline = 'alphabetic';
    const edge = endName ? x(end) - ink.measureText(endName).width - 30 : x(end) + 1;
    for (let time = Math.ceil(start / step) * step; time <= end; time += step) {
      const strong = time % named === 0;
      ink.fillStyle = strong ? colours.line : colours.grid;
      for (const area of areas) ink.fillRect(Math.round(x(time)), area.top, 1, area.bottom - area.top);
      if (strong && time >= 0 && x(time) < edge) {
        ink.fillStyle = colours.soft;
        ink.fillText(clock(time), x(time), height - 8);
      }
    }
    if (endName) {
      ink.fillStyle = colours.soft;
      ink.textAlign = 'right';
      ink.fillText(endName, x(end), height - 8);
    }
  }

  unsureBand(left, right, top, bottom) {
    const { ink, colours } = this;
    ink.save();
    ink.beginPath();
    ink.rect(left, top, right - left, bottom - top);
    ink.clip();
    ink.strokeStyle = colours.band;
    ink.lineWidth = 1;
    ink.beginPath();
    for (let start = left - (bottom - top); start < right; start += 7) {
      ink.moveTo(start, bottom);
      ink.lineTo(start + bottom - top, top);
    }
    ink.stroke();
    ink.restore();
  }

  names(left, score, voice, y, limits, texts) {
    const { ink, colours } = this;
    ink.textAlign = 'right';
    ink.textBaseline = 'middle';
    ink.font = `600 14px ${this.font}`;
    const [probable, doubtful] = limits.maybe ?? [limits.real, limits.synthetic];
    const zones = [['real', score.top, y(limits.real)], ['probable', y(limits.real), y(probable)], ['unsure', y(probable), y(doubtful)],
      ['probable', y(doubtful), y(limits.synthetic)], ['synthetic', y(limits.synthetic), score.bottom]];
    for (const [name, top, bottom] of zones) {
      if (bottom - top < 15) continue; // too thin for a name
      ink.fillStyle = colours[name] ?? colours.soft;
      ink.fillText(texts.axis[name], left - 10, (top + bottom) / 2, left - 12);
    }
    ink.fillStyle = colours.soft;
    ink.fillText(texts.voice, left - 10, (voice.top + voice.bottom) / 2, left - 12);
  }

  voice({ levels, speech, block }, { start, end, x }, area) {
    const { ink, colours } = this;
    const middle = (area.top + area.bottom) / 2;
    const half = (area.bottom - area.top) / 2 - 3;
    const first = Math.max(0, Math.floor(start / block));
    const last = Math.min(levels.length, Math.ceil(end / block));
    // on a long recording several blocks share a pixel: draw the loudest of them
    const group = Math.max(1, Math.round(1.6 / (x(block) - x(0))));
    const thickness = Math.max(1, (x(block * group) - x(0)) * 0.7);
    for (let i = first - first % group; i < last; i += group) {
      let level = 0;
      let spoken = 0;
      for (let k = i; k < Math.min(i + group, last); k++) {
        level = Math.max(level, levels[k]);
        spoken = Math.max(spoken, speech[k] ?? 0);
      }
      const size = Math.max(0.5, Math.sqrt(Math.min(1, level)) * half);
      ink.fillStyle = spoken >= 0.5 ? colours.ink : colours.line;
      ink.fillRect(x(i * block), middle - size, thickness, size * 2);
    }
  }

  scores({ readings }, { start, x }, y) {
    const { ink, colours } = this;
    const shown = readings.filter(reading => reading.time >= start - 2);
    ink.strokeStyle = colours.soft;
    ink.lineWidth = 1;
    ink.beginPath();
    for (const { time, score } of shown) {
      if (score === null) continue;
      const [cx, cy] = [x(time), y(score)];
      ink.moveTo(cx - 3, cy - 3); ink.lineTo(cx + 3, cy + 3);
      ink.moveTo(cx - 3, cy + 3); ink.lineTo(cx + 3, cy - 3);
    }
    ink.stroke();
    ink.lineCap = 'round';
    for (let i = 1; i < shown.length; i++) {
      const [from, to] = [shown[i - 1], shown[i]];
      if (from.average === null || to.average === null) continue;
      ink.strokeStyle = colours[to.leans ?? to.verdict] ?? colours.soft;
      ink.lineWidth = to.leans ? 1.5 : 3; // thinner when it is only probable
      ink.beginPath();
      ink.moveTo(x(from.time), y(from.average));
      ink.lineTo(x(to.time), y(to.average));
      ink.stroke();
    }
  }

  pen(right, height, colour) {
    const { ink } = this;
    ink.fillStyle = colour;
    ink.beginPath();
    ink.moveTo(right - 1, height);
    ink.lineTo(right + 12, height - 7);
    ink.lineTo(right + 12, height + 7);
    ink.fill();
  }
}

export function clock(seconds) {
  const whole = Math.floor(seconds);
  const [hours, minutes, rest] = [Math.floor(whole / 3600), Math.floor(whole / 60) % 60, whole % 60];
  return [...(hours ? [hours] : []), hours ? String(minutes).padStart(2, '0') : minutes, String(rest).padStart(2, '0')].join(':');
}
