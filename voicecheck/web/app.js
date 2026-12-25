import { LiveConnection, Problem, analyseRecording, microphones, openComputerSound, openMicrophone, sixteenBits, wav } from './sound.js';
import { Strip, clock } from './strip.js';
import { TEXTS } from './texts.js';

const KEPT = 300;  // seconds of live sound that stay in this page, for whoever wants to save them
const ENOUGH = 16; // seconds of a voice after which a lesson hardly gets better, see docs/REPORT.md

const $ = id => document.getElementById(id);
const about = await (await fetch('api/about')).json();
const limits = { real: about.real_above, synthetic: about.synthetic_below, maybe: about.maybe };
const strip = new Strip($('strip'));
const player = $('player');

let language = localStorage.getItem('voicecheck-language') ?? 'en';
let source = null;      // "microphone", "computer", "recording" or null
let stage = 'idle';     // "idle", "starting", "live", "reading", "done" or "problem"
let problem = null;
let connection = null;
let reading = null;     // AbortController of the recording being analysed
let sound = emptySound();
let recorded = null;    // the file on screen, analysed again after a lesson
let until = null;       // time of the last window to learn from, once someone starts to name the voice: another one may speak next
let learnt = null;      // [name, whether it is a machine] of the last lesson, or "problem"
let study = null;       // the panel "Listen and learn": its stage is "ready", "learning", "over" or "problem", and the rest is told by the program
let picks = null;       // what the file that is being chosen is for: "listen" or "learn"

function emptySound() {
  return { time: 0, levels: [], speech: [], readings: [], block: about.block, summary: null, delay: null, rate: null, kept: [] };
}

const text = () => ({ ...TEXTS[language], ...(about.early && TEXTS[language].early) });
const number = (value, options) => new Intl.NumberFormat(language, options).format(value);
const percent = value => number(value, { style: 'percent', maximumFractionDigits: 0 });
/** What to say about a reading, or about a whole recording: its verdict, or the side that is only probable. */
const answer = ({ verdict, leans } = { verdict: 'waiting' }) => leans ? `maybe-${leans}` : verdict;

// ---- what the program answers ----

async function receive(message) {
  if (message.type === 'sound') {
    sound.duration = message.duration;
    sound.levels = message.levels;
    if (study) study.begun = true;
  } else if (message.type === 'speech') {
    sound.speech.push(...message.speech);
  } else if (message.type === 'reading') {
    sound.readings.push(message);
    if (message.score !== null) sound.delay = message.delay ?? null;
    if (message.lesson && study?.stage === 'learning') Object.assign(study, message.lesson);
  } else if (message.type === 'summary') {
    sound.summary = message;
    stage = 'done';
    await endLesson();
  }
  show();
}

// ---- live sound ----

async function listen(kind, open, learn) {
  leaveLesson();
  stop();
  clear();
  if (learn) beginLesson(learn);
  recorded = learnt = null;
  $('part').value = '10';
  source = kind;
  stage = 'starting';
  show();
  let samples = 0;
  try {
    const stream = await open();
    if (source !== kind || stage !== 'starting') return stream.getTracks().forEach(track => track.stop());
    connection = await LiveConnection.open(stream, {
      learn,
      onSound(block, rate) {
        for (const sample of block) {
          const index = Math.floor(samples++ / (rate * sound.block));
          sound.levels[index] = Math.max(sound.levels[index] ?? 0, Math.abs(sample));
        }
        sound.time = samples / rate;
        sound.rate = rate;
        sound.kept.push(sixteenBits(block));
        if (sound.kept.length * block.length > KEPT * rate) sound.kept.shift();
        requestAnimationFrame(draw);
      },
      onMessage: receive,
      onEnd(reason) {
        connection = null;
        reason ? fail(reason) : end();
      },
    });
    stage = 'live';
    if (study) study.begun = true;
    if (kind === 'microphone') await listDevices(stream);
  } catch (error) {
    if (!(error instanceof Problem)) throw error;
    fail(error.message);
  }
  show();
}

async function listDevices(stream) {
  const used = stream.getAudioTracks()[0].getSettings().deviceId;
  const devices = await microphones();
  $('device').replaceChildren(...devices.map(({ deviceId, label }) => new Option(label, deviceId, false, deviceId === used)));
  $('devices').hidden = devices.length < 2;
}

function clear() {
  sound = emptySound();
  until = null;
}

function stop() {
  reading?.abort();
  reading = null;
  connection?.close();
  $('devices').hidden = true;
  player.pause();
  player.hidden = true;
}

function end() {
  if (stage === 'live' || stage === 'starting') {
    // the paper stays on screen as a recording of what was heard
    stage = 'done';
    $('devices').hidden = true;
  }
  endLesson();
  show();
}

function fail(reason) {
  stage = 'problem';
  problem = reason;
  $('devices').hidden = true;
  endLesson();
  show();
}

// ---- recordings ----

async function analyse(file, learn) {
  leaveLesson();
  stop();
  clear();
  if (learn) beginLesson(learn);
  recorded = file;
  $('part').value = 'Infinity';
  source = 'recording';
  stage = 'reading';
  show();
  const current = reading = new AbortController();
  URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(file);
  try {
    await analyseRecording(file, message => {
      if (reading !== current) return;
      player.hidden = false;
      receive(message);
    }, current.signal, learn);
  } catch (error) {
    if (reading !== current) return;
    if (!(error instanceof Problem)) throw error;
    fail(error.message);
  }
}

// ---- a voice learnt while it speaks ----

const beginLesson = name => { study = { stage: 'learning', name, begun: false, counts: false, voices: [] }; };

/** The name that was typed, or the one proposed. */
const studyName = () => $('study-name').value.trim() || $('study-name').placeholder;

function proposedName() {
  const taken = (about.taught ?? []).map(({ name }) => name);
  let next = 1;
  while (taken.includes(text().aiVoice(next))) next++;
  return text().aiVoice(next);
}

function learnFrom(kind) {
  if (kind === 'recording') choose('learn');
  else listen(kind, kind === 'computer' ? openComputerSound : () => openMicrophone(), studyName());
}

/** Something changes in the lesson, or it ends. The program answers with what it knows now, also of the voices taught before. */
async function changeLesson(what) {
  const current = study;
  let answer;
  try {
    answer = await post('api/lesson', what);
    about.taught = answer.taught;
  } catch {
    answer = null;
  }
  if (study === current) Object.assign(study, answer?.lesson, answer ? what.over && { stage: 'over' } : { stage: 'problem' });
  showTaught();
  show();
}

/** The lesson stops, or the sound does. If this sound never came, the lesson can be tried again. */
async function endLesson() {
  if (study?.stage !== 'learning') return;
  if (study.begun) await changeLesson({ over: true });
  else study = { stage: 'ready' };
}

/** Something else will be listened to. The program keeps what was learnt when the sound stops, and the page only needs the new list. */
async function leaveLesson() {
  const left = study?.stage === 'learning';
  study = null;
  if (!left) return;
  const now = await fetch('api/about').then(answer => answer.json()).catch(() => about);
  about.taught = now.taught;
  showTaught();
}

function showStudy() {
  const words = text();
  $('learn').hidden = !about.taught;
  $('learn').setAttribute('aria-expanded', String(Boolean(study)));
  $('study').hidden = !study;
  if (!study) return;
  const focused = document.activeElement; // a browser forgets it as soon as it is hidden
  const { stage: now, counts, voices = [] } = study;
  const mine = voices.find(one => one.learnt);
  const other = voices.some(one => one.speaks && !one.learnt);
  const whole = seconds => number(seconds, { maximumFractionDigits: 0 });
  const said = words.study;
  const state = {
    ready: () => said.ready,
    learning: () => !mine ? said.listening : other ? said.other : !counts ? said.human : mine.seconds < ENOUGH ? said.learning : said.enough,
    over: () => counts ? said.over(study.name, whole(mine.seconds)) : mine ? said.short : said.nothing,
    problem: () => said.problem,
  }[now]();
  if ($('study-state').textContent !== state) $('study-state').textContent = state;
  $('study-heard').hidden = !mine && now !== 'learning';
  $('study-bar').value = Math.min(ENOUGH, mine?.seconds ?? 0);
  $('study-bar').setAttribute('aria-label', words.learn);
  $('study-seconds').textContent = `${whole(mine?.seconds ?? 0)} s`;
  $('study-before').textContent = mine ? words.without(words[answer(mine)]) : '';
  $('study-name').placeholder = study.name ?? proposedName();
  $('study-sources').hidden = now !== 'ready';
  $('study-end').hidden = now !== 'learning';
  $('study-again').hidden = now === 'ready' || now === 'learning';
  $('study-note').textContent = now === 'over' ? words.studyKept : words.studyNote;
  // the voices are told apart: the person who talks to the machine should not be learnt
  const short = now === 'over' && !counts;
  $('study-voices').hidden = voices.length < (short ? 1 : 2);
  while ($('study-voices').childElementCount > voices.length) $('study-voices').lastElementChild.remove();
  voices.forEach((one, i) => {
    const line = $('study-voices').children[i] ?? $('study-voices').appendChild(voiceLine()); // the same line each second: its button may be under a finger
    const [heard, kind, button] = line.children;
    line.className = one.speaks && now === 'learning' ? 'speaks' : '';
    heard.textContent = words.voiceHeard(i + 1, clock(one.since), whole(one.seconds));
    kind.textContent = !one.learnt ? words.setAside : counts ? words.isLearnt : '';
    button.hidden = one.learnt && !short;
    button.textContent = one.learnt ? words.learnAnyway : words.learnInstead;
    button.onclick = () => changeLesson({ voice: one.place });
  });
  // whoever uses the keyboard stays in the panel
  if ($('study').contains(focused) && focused.closest('[hidden]')) $({ ready: 'study-name', learning: 'study-end' }[now] ?? 'study-again').focus();
}

const voiceLine = () => $('voice').content.firstElementChild.cloneNode(true);

// ---- voices taught ----

/** The windows to learn from: whole ones, in the seconds asked for, up to the last one where someone speaks. */
function lesson() {
  const whole = sound.readings.filter(one => one.heard && one.length >= 4);
  const last = until ?? whole.at(-1)?.time;
  const from = last - Number($('part').value);
  return whole.filter(one => one.time <= last && one.time - one.length >= from - 0.1).slice(-1000);
}

const span = windows => [Math.max(0, windows[0].time - windows[0].length), windows.at(-1).time];

async function post(path, body) {
  const answer = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!answer.ok) throw new Error(answer.status);
  return answer.json();
}

async function change(path, voice) {
  try {
    about.taught = await post(path, voice);
    return true;
  } catch {
    learnt = 'problem';
    return false;
  }
}

async function teach(machine) {
  const windows = lesson();
  const name = $('name').value.trim();
  if (!windows.length || !name) return;
  const [from, to] = span(windows);
  if (await change('api/taught', { name, machine, seconds: to - from, heard: windows.map(({ heard }) => heard) })) {
    learnt = [name, machine];
    until = null;
    $('teach').reset(); // back to the last 10 seconds
    showTaught();
    if (recorded) return analyse(recorded); // the same sound, with what was just learnt
  }
  show();
}

function showLesson() {
  const words = text();
  const windows = lesson();
  // one way to teach at a time, and a single list of the voices taught
  $('lesson').hidden = !about.taught || Boolean(study);
  if ($('study').contains($('known')) !== Boolean(study)) $(study ? 'study-note' : 'lesson-note').before($('known'));
  $('known').hidden = !about.taught?.length || study?.stage === 'learning';
  // while a voice is being taught, the buttons do not move each time the answer gets shorter
  $('answer').style.minHeight = $('lesson').open ? `${$('answer').offsetHeight}px` : '';
  $('moment-learnt').textContent = windows.length ? words.learning(...span(windows).map(time => clock(time))) : words.tooShort;
  for (const button of $('teach').querySelectorAll('button')) button.disabled = !windows.length;
  const said = learnt === 'problem' ? words.notLearnt : learnt ? words.learnt(...learnt) : '';
  if ($('learnt').textContent !== said) $('learnt').textContent = said;
}

function showTaught() {
  const words = text();
  $('names').replaceChildren(...(about.taught ?? []).filter(({ machine }) => machine).map(({ name }) => new Option(name)));
  $('taught').replaceChildren(...(about.taught ?? []).map(({ name, machine, seconds }) => {
    const line = voiceLine();
    const [voice, kind, forget] = line.children;
    voice.textContent = name;
    kind.textContent = `${machine ? words.machine : words.person}, ${number(seconds, { maximumFractionDigits: 0 })} s`;
    forget.textContent = words.forget;
    forget.setAttribute('aria-label', `${words.forget} ${name}`);
    forget.onclick = async () => {
      if (await change('api/taught/forget', { name, machine })) learnt = null;
      if (machine && study?.stage === 'over' && study.name === name) study = { stage: 'ready' };
      showTaught();
      show();
    };
    return line;
  }));
}

/** The voice taught that explains an answer, if there is one. */
function resembles(said, name) {
  const machine = ['synthetic', 'maybe-synthetic', 'partly'].includes(said);
  return about.taught?.some(one => one.name === name && one.machine === machine) ? ` ${text().like(name)}` : '';
}

// ---- the page ----

function headline() {
  const words = text();
  if (stage === 'problem') return [words.problem, words.problems[problem] ?? words.problems.lost];
  if (stage === 'reading') {
    const done = sound.duration ? Math.min(1, sound.speech.length * sound.block / sound.duration) : 0;
    return words.reading(percent(done));
  }
  const right = about.measured.probable_percent && percent(about.measured.probable_percent / 100);
  if (stage === 'done' && sound.summary) {
    if (study?.stage === 'over' && study.counts) return words.voiceLearnt; // the average would mix what came before the lesson and after
    const { scored, passage, like } = sound.summary;
    const said = answer(sound.summary);
    return [said === 'waiting' ? words.silence[0] : words[said], words.whole[said](number(scored), clock(passage), right) + resembles(said, like), said];
  }
  const last = sound.readings.at(-1);
  if (stage === 'live' || (stage === 'done' && last)) {
    const said = answer(last);
    if (said !== 'waiting') {
      const explained = (last.confirmed ? words.live : words.first)[said];
      return [words[said], (typeof explained === 'function' ? explained(right) : explained) + resembles(said, last.like), said];
    }
    if (stage === 'done') return words.stopped(sound.readings.some(one => answer(one) !== 'waiting'));
    const silent = last?.score === null && sound.readings.some(({ score }) => score !== null);
    return silent ? words.silence : words.listening;
  }
  return stage === 'starting' ? words.starting : words.idle;
}

function show() {
  const words = text();
  const [title, explanation, verdict = ''] = headline();
  if ($('verdict').textContent !== title) $('verdict').textContent = title;
  if ($('explanation').textContent !== explanation) $('explanation').textContent = explanation;
  $('verdict').dataset.verdict = verdict;

  const busy = ['starting', 'live', 'reading'].includes(stage);
  $('stop').hidden = !busy;
  for (const kind of ['microphone', 'computer', 'recording']) $(kind).setAttribute('aria-pressed', String(busy && source === kind));

  $('heard').textContent = clock(sound.speech.filter(probability => probability >= 0.5).length * sound.block);
  $('scored').textContent = number(sound.readings.filter(({ score }) => score !== null).length);
  $('delay').textContent = sound.delay === null ? '–' : `${number(sound.delay, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} s`;
  $('model').textContent = about.detector;

  const changes = sound.readings.filter((one, i) => answer(one) !== answer(sound.readings[i - 1]));
  $('journal').hidden = !changes.length;
  if ($('changes').childElementCount !== changes.length || $('changes').lang !== language) {
    $('changes').lang = language;
    $('changes').replaceChildren(...changes.map(one => {
      const line = document.createElement('li');
      const when = document.createElement('time');
      when.textContent = clock(one.time);
      line.append(when, one.average === null ? words.silence[0] : words[answer(one)]); // nothing is kept after a silence
      return line;
    }));
    $('changes').scrollTop = $('changes').scrollHeight;
  }
  $('save-sound').hidden = stage !== 'done' || !sound.kept.length;
  document.body.classList.toggle('seekable', !player.hidden);
  showStudy();
  showLesson();
  draw();
}

function draw() {
  const playable = !player.hidden && sound.duration;
  strip.draw(sound, limits, text(), { running: stage !== 'done', cursor: playable ? player.currentTime : undefined });
  $('strip').setAttribute('aria-label', `${$('verdict').textContent}. ${text().legend}`);
  let moment = text().legend;
  if (playable && player.currentTime > 0) {
    const at = sound.readings.findLast(({ time }) => time <= player.currentTime);
    moment = text().moment(clock(player.currentTime), text()[answer(at)]);
  }
  if ($('moment').textContent !== moment) $('moment').textContent = moment;
  if (playable && !player.paused) requestAnimationFrame(draw);
}

function setLanguage(chosen) {
  language = chosen;
  localStorage.setItem('voicecheck-language', chosen);
  document.documentElement.lang = chosen;
  for (const element of document.querySelectorAll('[data-text]')) element.textContent = text()[element.dataset.text];
  for (const button of document.querySelectorAll('[data-language]')) button.setAttribute('aria-pressed', String(button.dataset.language === chosen));
  const { reliable, eer_percent: error, unknown_engine_percent: unknown, recent_percent: recent, accused_percent: accused } = about.measured;
  const [advice, ...shares] = !reliable ? ['warning', error] : recent === undefined ? ['caution', error, unknown] : [recent < 50 ? 'missed' : 'recent', recent, accused];
  $('measured').className = advice === 'warning' || advice === 'missed' ? 'warning' : 'caution';
  $('measured').textContent = text()[advice](about.detector, ...shares.map(share => percent(share / 100)));
  showTaught();
  show();
}

function save() {
  const columns = ['time', 'length', 'speech', 'score', 'average', 'verdict', 'confirmed', 'leans', 'like'];
  const cell = value => /[",]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value;
  const lines = sound.readings.map(one => columns.map(column => cell(one[column] ?? '')).join(','));
  keep(new Blob([[columns.join(','), ...lines, ''].join('\n')], { type: 'text/csv' }), 'voice-check.csv');
}

function keep(file, name) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(file);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function choose(use) {
  picks = use;
  $('file').click();
}

$('microphone').onclick = () => listen('microphone', () => openMicrophone());
$('computer').onclick = () => listen('computer', openComputerSound);
$('device').onchange = event => {
  const chosen = event.target.value;
  listen('microphone', () => openMicrophone(chosen), study?.stage === 'learning' && study.name);
};
$('recording').onclick = () => choose('listen');
$('file').onchange = event => {
  const [file] = event.target.files;
  event.target.value = '';
  learnt = null;
  if (file) analyse(file, picks === 'learn' && studyName());
};
$('stop').onclick = () => {
  const wasReading = stage === 'reading';
  stop();
  if (wasReading || stage === 'starting') {
    stage = 'idle';
    clear();
    endLesson();
  }
  show();
};

function openLesson() {
  $('study-name').value = '';
  if (stage === 'live') { // what is being heard is learnt from now on
    beginLesson(proposedName());
    connection.learn(study.name);
    study.begun = true;
  } else {
    study = { stage: 'ready' };
  }
  show();
}

$('learn').onclick = () => {
  if (study?.stage === 'learning') return endLesson();
  if (!study) return openLesson();
  study = null;
  show();
};
$('study-form').onsubmit = event => {
  event.preventDefault();
  if (study.stage === 'ready') learnFrom(event.submitter?.value ?? 'microphone');
};
$('study-name').onchange = () => {
  if (study.stage === 'learning' || study.stage === 'over') changeLesson({ name: studyName() });
};
$('study-end').onclick = endLesson;
$('study-again').onclick = openLesson;
$('lesson').ontoggle = () => {
  if ($('lesson').open) $('name').focus();
  else until = learnt = null;
  show();
};
$('name').onfocus = () => {
  // while a name is typed the sound goes on, and someone else may speak
  until ??= lesson().at(-1)?.time ?? null;
  show();
};
$('part').onchange = show;
$('teach').onsubmit = event => {
  event.preventDefault();
  teach(event.submitter?.value !== 'person');
};
$('save').onclick = save;
$('save-sound').onclick = () => keep(wav(sound.kept, sound.rate), 'voice-check.wav');
$('strip').onclick = event => {
  if (!player.hidden && sound.duration) player.currentTime = strip.scale(sound).time(event.offsetX);
};
player.onplay = player.onseeked = player.onpause = draw;
for (const button of document.querySelectorAll('[data-language]')) button.onclick = () => setLanguage(button.dataset.language);
new ResizeObserver(draw).observe($('strip'));
document.fonts.ready.then(draw);
setLanguage(language in TEXTS ? language : 'en');
