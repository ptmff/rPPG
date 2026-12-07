// End-to-end test with the public VitalLens sample_video_2 and a file-backed camera.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const { resolve } = require("node:path");

async function main() {
  const [clip, camera] = process.argv.slice(2);
  assert.ok(clip && camera, "Pass sample_video_2.mp4 and its Y4M conversion");
  const browser = await chromium.launch({
    ...(process.env.CHROME_BIN && { executablePath: process.env.CHROME_BIN }),
    chromiumSandbox: true,
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
      "--use-file-for-fake-video-capture=" + resolve(camera)],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.addInitScript(() => {
      const native = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      window.cameraCalls = 0;
      navigator.mediaDevices.getUserMedia = async constraints => {
        window.cameraCalls++;
        if (window.denyCamera) throw new DOMException("Test", "NotAllowedError");
        return native(constraints);
      };
      const NativeSocket = WebSocket;
      window.WebSocket = class extends NativeSocket {
        constructor(...args) { super(...args); window.measureSocket = this; }
      };
    });
    await page.goto(process.env.RPPG_URL || "http://127.0.0.1:8765");
    const status = text => page.getByText(text, { exact: true }).waitFor({ timeout: 32000 });
    const read = async () => {
      await status("Пульс оценён");
      const bpm = Number(await page.locator("#bpm").innerText());
      assert.ok(bpm >= 54 && bpm <= 68, "Unexpected sample pulse: " + bpm);
      return bpm;
    };
    const open = async () => {
      const chooser = page.waitForEvent("filechooser");
      await page.getByRole("button", { name: "Открыть видео" }).click();
      await (await chooser).setFiles(clip);
    };
    await open();
    const fileBpm = await read();
    await status("Запись закончилась");
    assert.equal(await page.evaluate(() => window.cameraCalls), 0);
    assert.match(await page.locator("#summary").innerText(), /подтверждённая оценка/);
    assert.equal(await page.locator("#bpm").innerText(), "—");
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);

    const start = () => page.getByRole("button", { name: "Начать измерение" }).click();
    await start();
    const cameraBpm = await read();
    const track = await page.evaluateHandle(() => document.querySelector("video").srcObject.getVideoTracks()[0]);
    await page.evaluate(() => window.measureSocket.close());
    await status("Связь с обработкой прервалась");
    assert.equal(await track.evaluate(t => t.readyState), "ended");
    await page.evaluate(() => { window.denyCamera = true; });
    await start();
    await status("Камера недоступна");
    await open();
    await status("Собираем сигнал");
    assert.equal(await page.locator("#bpm").innerText(), "—");
    await page.getByRole("button", { name: "Остановить" }).click();
    await status("Измерение остановлено");
    assert.deepEqual(errors, []);
    console.log("File, virtual camera, disconnection, permission denial and restart passed.", {fileBpm, cameraBpm});
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
