"use strict";

const byId = (id) => document.getElementById(id);
const video = byId("preview");
const startButton = byId("start");
const stopButton = byId("stop");
const openFileButton = byId("open-file");
const exampleButton = byId("example");
const fileInput = byId("file");
const summary = byId("summary");
const progress = byId("progress");
const method = byId("method");
const faceOverlay = byId("face-overlay");
const faceContext = faceOverlay.getContext("2d");
const chart = byId("chart");
const chartContext = chart.getContext("2d");
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d", { willReadFrequently: true, alpha: false });
const maxSide = 320;
const headerSize = 12;
const frameInterval = 1 / 30;
const mediaClockTolerance = 0.006;
const previousReadingLimit = 30000;
const timeoutMs = 4000;
const loadTimeoutMs = 25000;

const states = {
  idle: ["Готово к измерению", "Расположите лицо в центре кадра и постарайтесь сидеть спокойно."],
  requesting: ["Запрашиваем камеру", "Разрешите доступ к камере в браузере."],
  connecting: ["Подключаем обработку", "Подождите, пока откроется измерение."],
  loading: ["Загружаем RhythmMamba", "При первом запуске загрузка модели может занять несколько секунд."],
  estimating: ["Вычисляем пульс", "Лицо в кадре. Обрабатываем накопленные кадры."],
  collecting: ["Собираем сигнал", "Посмотрите на камеру и сохраняйте положение головы."],
  no_face: ["Лицо не видно", "Расположите лицо в центре кадра."],
  multiple_faces: ["В кадре несколько лиц", "Оставьте в кадре только одного человека."],
  position: ["Измените положение", "Подвиньтесь ближе и оставьте лицо целиком в кадре."],
  lighting: ["Проверьте освещение", "Направьте на лицо ровный свет и уберите яркую подсветку сзади."],
  motion: ["Слишком много движения", "Сохраняйте спокойное положение головы."],
  frozen: ["Изображение остановилось", "Кадры повторяются. Проверьте видеопоток или добавьте света."],
  low_fps: ["Камера даёт мало кадров", "Закройте другие программы, использующие камеру, и добавьте света."],
  refining: ["Уточняем пульс", "Сверяем оценки по лбу и щекам. Сохраняйте спокойное положение головы."],
  weak_signal: ["Пульс пока не определён", "Подвиньтесь ближе, направьте свет на лицо и удерживайте голову спокойно. Замер продолжается."],
  ready: ["Пульс оценён", "Оценка обновляется, пока видны лицо и достаточный сигнал."],
  denied: ["Камера недоступна", "Разрешите доступ к камере в настройках сайта, затем повторите измерение."],
  missing: ["Камера не найдена", "Подключите камеру и повторите измерение."],
  busy: ["Камера не запустилась", "Закройте другие приложения, использующие камеру, и попробуйте снова."],
  unavailable: ["Камера недоступна в этой вкладке", "Откройте сайт в браузере на локальном адресе или через HTTPS."],
  interrupted: ["Связь с обработкой прервалась", "Проверьте, что локальный сервер запущен, затем повторите измерение."],
  ended: ["Камера отключилась", "Проверьте подключение камеры и начните измерение заново."],
  finished: ["Запись закончилась", "Можно открыть другое видео или начать измерение с камеры."],
  loading_example: ["Открываем демозапись", "Если пример ещё не установлен, он загрузится с GitHub (16 МБ)."],
  example_error: ["Пример недоступен", "Проверьте подключение к интернету или выберите «Открыть видео» для локальной записи."],
  invalid_video: ["Не удалось прочитать видео", "Откройте видеофайл в формате, который поддерживает этот браузер."],
  stopped: ["Измерение остановлено", "Камера выключена. Можно начать новый замер."],
};

let active = null;
let renderedState = null;

function drawHistory(samples) {
  byId("history").hidden = samples.length < 2;
  if (samples.length < 2) return;

  const w = chart.width;
  const h = chart.height;
  const first = samples[0].t;
  const span = Math.max(1, samples.at(-1).t - first);
  const values = samples.map((sample) => sample.bpm);
  const middle = (Math.max(...values) + Math.min(...values)) / 2;
  const amplitude = Math.max(5, Math.max(...values) - middle + 2);
  chart.setAttribute("aria-label", "Последние оценки пульса, уд/мин: " + values.join(", "));
  chartContext.clearRect(0, 0, w, h);
  chartContext.strokeStyle = "#087361";
  chartContext.lineWidth = 2.5;
  chartContext.lineJoin = "round";
  chartContext.lineCap = "round";
  chartContext.beginPath();
  samples.forEach((point, index) => {
    const x = 10 + (w - 20) * (point.t - first) / span;
    const y = h / 2 - (point.bpm - middle) * (h / 2 - 7) / amplitude;
    if (index && point.t - samples[index - 1].t <= 2.5) chartContext.lineTo(x, y);
    else chartContext.moveTo(x, y);
  });
  chartContext.stroke();
}

function render(result) {
  const smallFace = result.face && result.face[2] * video.videoWidth / Math.max(video.videoWidth, video.videoHeight) < 0.22;
  const needsCloserFace = smallFace && ["weak_signal", "refining"].includes(result.state);
  const displayState = needsCloserFace ? "closer_" + result.state : result.state;
  if (displayState !== renderedState) {
    const [title, guidance] = states[result.state];
    const help = needsCloserFace
      ? "Лицо занимает мало места в кадре. Подвиньтесь ближе, чтобы лоб и щёки были хорошо видны."
      : guidance;
    byId("status-title").textContent = title;
    byId("status-help").textContent = help;
    renderedState = displayState;
  }
  progress.max = result.window_seconds ?? 10;
  progress.value = result.seconds ?? 0;
  const elapsed = byId("elapsed");
  elapsed.hidden = !["collecting", "refining"].includes(result.state);
  if (!elapsed.hidden) {
    const label = Math.floor(progress.value) + " из " + progress.max + " с";
    if (elapsed.textContent !== label) elapsed.textContent = label;
  }
  const now = performance.now();
  const isLive = result.state === "ready" && Number.isFinite(result.bpm);
  if (active && isLive && result.sampled_at !== active.lastSample) {
    active.lastSample = result.sampled_at;
    active.count++;
    const samplingDelay = Math.max(0, active.lastMediaTime - result.sampled_at);
    active.lastReading = { bpm: result.bpm, at: now - 1000 * samplingDelay };
    active.history.push({ t: result.sampled_at, bpm: result.bpm });
    if (active.history.length > 30) active.history.shift();
    drawHistory(active.history);
  }

  if (active && result.state === "multiple_faces" && active.lastReading) {
    active.lastReading = null;
    active.lastSample = null;
    active.count = 0;
    active.history.length = 0;
    drawHistory([]);
  }
  const last = active?.lastReading;
  const age = last ? now - last.at : Infinity;
  const showPrevious = !isLive && age < previousReadingLimit;
  const value = byId("bpm");
  const number = isLive ? result.bpm : showPrevious ? last.bpm : null;
  value.textContent = number === null ? "—" : Math.round(number);
  value.parentElement.classList.toggle("reading-previous", showPrevious);

  const quality = byId("quality");
  quality.hidden = !isLive && !showPrevious;
  quality.classList.toggle("quality-previous", showPrevious);
  if (showPrevious) {
    const elapsed = age < 1000 ? "только что" : Math.floor(age / 1000) + " с назад";
    quality.textContent = "Последняя оценка · " + elapsed;
  } else if (isLive) {
    quality.textContent = result.quality === "strong" ? "Хороший сигнал" : "Пригодный сигнал";
  }
}

function drawFace(box) {
  const width = faceOverlay.clientWidth;
  const height = faceOverlay.clientHeight;
  const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
  if (faceOverlay.width !== width || faceOverlay.height !== height) {
    faceOverlay.width = width;
    faceOverlay.height = height;
  }
  faceContext.clearRect(0, 0, width, height);
  byId("guide").hidden = Boolean(box);
  const label = byId("camera-state");
  if (active?.stream || active?.fileURL) {
    label.textContent = box ? "Лицо найдено" : (active.fileURL ? "Видеозапись" : "Камера включена");
  }
  if (!box || !Number.isFinite(scale)) return;

  const imageWidth = video.videoWidth * scale;
  const imageHeight = video.videoHeight * scale;
  const [x, y, w, h] = box;
  faceContext.strokeStyle = "#84f4d0";
  faceContext.lineWidth = 2;
  const left = active?.fileURL ? x : 1 - x - w;
  faceContext.strokeRect((width - imageWidth) / 2 + left * imageWidth,
    (height - imageHeight) / 2 + y * imageHeight, w * imageWidth, h * imageHeight);
}

function showCamera(on) {
  byId("camera-state").textContent = on ? (active?.fileURL ? "Видеозапись" : "Включена") : "Выключена";
  byId("camera-state").classList.toggle("active", on);
  byId("preview-placeholder").hidden = on;
  video.hidden = !on;
}

function stop(state, focus = false) {
  const session = active;
  active = null;
  if (session) {
    clearInterval(session.watchdog);
    session.events.abort();
    if (session.cancelFrame) session.cancelFrame();
    if (session.socket) session.socket.close();
    session.stream?.getTracks().forEach((track) => track.stop());
  }
  video.pause();
  video.srcObject = null;
  if (session?.fileURL) {
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(session.fileURL);
  }
  video.classList.remove("recording");
  exampleButton.hidden = false;
  openFileButton.hidden = false;
  startButton.hidden = false;
  stopButton.hidden = true;
  method.disabled = false;
  byId("camera-title").textContent = "Камера";
  showCamera(false);
  drawFace(null);
  drawHistory([]);
  render({ state });
  summary.hidden = !session || !["finished", "stopped"].includes(state);
  if (!summary.hidden) {
    summary.textContent = session.count
      ? "Последняя подтверждённая оценка — " + Math.round(session.lastReading.bpm) +
        " уд/мин. Всего оценок за замер — " + session.count + "."
      : "За этот замер подтвердить пульс не удалось.";
  }
  if (focus) startButton.focus();
}

function sendFrame(session, mediaTime) {
  if (session.waiting || session.socket.readyState !== WebSocket.OPEN ||
      session.socket.bufferedAmount > 0 || !video.videoWidth ||
      mediaTime <= session.lastMediaTime || mediaTime + mediaClockTolerance < session.nextMediaTime) return;

  const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight));
  const width = Math.round(video.videoWidth * scale);
  const height = Math.round(video.videoHeight * scale);
  if (width < 64 || height < 64) {
    stop("busy", true);
    return;
  }
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }

  context.drawImage(video, 0, 0, width, height);
  const pixels = context.getImageData(0, 0, width, height).data;
  const packet = new ArrayBuffer(headerSize + pixels.length);
  const header = new DataView(packet);
  header.setFloat64(0, mediaTime, true);
  header.setUint16(8, width, true);
  header.setUint16(10, height, true);
  new Uint8Array(packet, headerSize).set(pixels);

  session.waiting = true;
  session.nextMediaTime = Math.max(session.nextMediaTime + frameInterval, mediaTime + frameInterval - mediaClockTolerance);
  session.lastMediaTime = mediaTime;
  session.socket.send(packet);
}

function capture(session) {
  const useVideoClock = typeof video.requestVideoFrameCallback === "function";
  function schedule() {
    if (useVideoClock) {
      const id = video.requestVideoFrameCallback(tick);
      session.cancelFrame = () => video.cancelVideoFrameCallback(id);
    } else {
      const id = requestAnimationFrame(tick);
      session.cancelFrame = () => cancelAnimationFrame(id);
    }
  }
  function tick(_now, metadata) {
    if (active !== session) return;
    if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
      sendFrame(session, useVideoClock ? metadata.mediaTime : video.currentTime);
    }
    if (active === session) schedule();
  }
  schedule();
}

function connect(session) {
  const url = new URL("/measure", location.href);
  url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  if (session.method) url.searchParams.set("method", session.method);
  const socket = new WebSocket(url);
  session.socket = socket;
  session.lastReply = performance.now();
  session.timeout = loadTimeoutMs;

  socket.addEventListener("message", (event) => {
    if (active !== session) return;
    const result = JSON.parse(event.data);
    session.waiting = false;
    session.lastReply = performance.now();
    if (result.state === "loading") {
      render(result);
    } else if (result.state === "connected") {
      session.timeout = timeoutMs;
      progress.max = result.window;
      render({ state: "collecting" });
      capture(session);
      if (session.fileURL) video.play().catch(() => {
        if (active === session) stop("invalid_video", true);
      });
    } else {
      drawFace(result.face);
      render(result);
      if (session.ended) stop("finished", true);
    }
  });
  const disconnected = () => {
    if (active === session) stop("interrupted", true);
  };
  socket.addEventListener("close", disconnected);
  socket.addEventListener("error", disconnected);
  session.watchdog = setInterval(() => {
    if (performance.now() - session.lastReply > session.timeout) disconnected();
  }, 250);
}

async function start(file, example = false) {
  if (active) return;
  if (!file && !example && !navigator.mediaDevices?.getUserMedia) {
    stop("unavailable", true);
    return;
  }
  const session = {
    events: new AbortController(), count: 0, method: method.value, history: [], waiting: false, lastSample: null, lastMediaTime: -Infinity, nextMediaTime: -Infinity,
  };
  active = session;
  exampleButton.hidden = true;
  openFileButton.hidden = true;
  summary.hidden = true;
  method.disabled = true;
  startButton.hidden = true;
  stopButton.hidden = false;
  stopButton.focus();
  if (example) {
    render({ state: "loading_example" });
    const timer = setTimeout(() => session.events.abort(), 90000);
    try {
      const response = await fetch("/example.mp4", {
        signal: session.events.signal, credentials: "omit", referrerPolicy: "no-referrer",
      });
      if (!response.ok) throw new Error("Example download failed");
      file = await response.blob();
    } catch {
      if (active === session) stop("example_error", true);
      return;
    } finally {
      clearTimeout(timer);
    }
    if (active !== session) return;
  }
  if (file) {
    render({ state: "connecting" });
    session.fileURL = URL.createObjectURL(file);
    const options = { signal: session.events.signal };
    video.addEventListener("error", () => stop("invalid_video", true), options);
    video.addEventListener("ended", () => {
      session.ended = true;
      if (!session.waiting) stop("finished", true);
    }, options);
    byId("camera-title").textContent = example ? "Демо · VitalLens" : "Видеозапись";
    video.classList.add("recording");
    video.autoplay = false;
    video.src = session.fileURL;
    showCamera(true);
    connect(session);
    return;
  }
  render({ state: "requesting" });

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 } },
    });
    if (active !== session) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    session.stream = stream;
    for (const track of stream.getVideoTracks()) {
      track.addEventListener("ended", () => {
        if (active === session) stop("ended", true);
      }, { signal: session.events.signal });
    }
    render({ state: "connecting" });
    showCamera(true);
    video.srcObject = stream;
    await video.play();
    if (active === session) connect(session);
  } catch (error) {
    if (active !== session) return;
    const reasons = {
      NotAllowedError: "denied", SecurityError: "denied", NotFoundError: "missing",
      OverconstrainedError: "missing",
    };
    stop(reasons[error.name] ?? "busy", true);
  }
}

startButton.addEventListener("click", () => start());
exampleButton.addEventListener("click", () => start(null, true));
openFileButton.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  fileInput.value = "";
  if (file) start(file);
});
stopButton.addEventListener("click", () => stop("stopped", true));
window.addEventListener("pagehide", () => {
  if (active) stop("stopped");
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden && active) stop("stopped");
});
