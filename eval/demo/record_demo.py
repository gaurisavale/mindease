"""Records the README demo: English, Hinglish, Marathi and Hindi messages, airplane mode (offline reload),
and crisis escalation, with a live counter of requests to other servers.

    npm run dev:mock &      # or any static server for public/ on :3000
    python eval/demo/record_demo.py     -> docs/demo.mp4, docs/demo.gif

The badge in the top corner is injected by this script (not part of the app). It counts every network
request the page makes to another origin, using the browser's Resource Timing API, and shows whether
the browser is online.
"""
import glob, os, shutil, subprocess, tempfile
from playwright.sync_api import sync_playwright

URL = os.environ.get("DEMO_URL", "http://localhost:3000/#chat")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "docs")

BADGE = r"""
(() => {
  const mk = () => {
    if (document.getElementById('demo-badge') || !document.body) return;
    const b = document.createElement('div');
    b.id = 'demo-badge';
    b.style.cssText = 'position:fixed;left:16px;top:84px;z-index:99999;font:600 14px/1.3 system-ui,sans-serif;padding:10px 14px;border-radius:12px;background:#1d1b22;color:#fff;box-shadow:0 6px 20px rgba(0,0,0,.25);pointer-events:none';
    document.body.appendChild(b);
    const ext = new Set();
    const tick = () => {
      for (const e of performance.getEntriesByType('resource')) if (!e.name.startsWith(location.origin)) ext.add(e.name);
      const on = navigator.onLine;
      b.innerHTML = (on ? '<span style="color:#7ee2a8">● Online</span>' : '<span style="color:#ffc46b">✈ Airplane mode: offline</span>') +
        `<br><span style="font-weight:500;opacity:.85">Requests to other servers: ${ext.size}</span>`;
    };
    tick(); setInterval(tick, 250);
  };
  document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', mk) : mk();
})();
"""
CAPTION = r"""(t) => {
  let c = document.getElementById('demo-cap');
  if (!c) { c = document.createElement('div'); c.id = 'demo-cap';
    c.style.cssText = 'position:fixed;left:50%;top:14px;transform:translateX(-50%);z-index:99999;font:600 17px/1.3 system-ui,sans-serif;padding:10px 18px;border-radius:999px;background:#e8603c;color:#fff;box-shadow:0 6px 20px rgba(0,0,0,.2);pointer-events:none;transition:opacity .3s';
    document.body.appendChild(c); }
  c.textContent = t; c.style.opacity = t ? 1 : 0;
}"""


def main():
    tmp = tempfile.mkdtemp()
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 1280, "height": 760}, record_video_dir=tmp, record_video_size={"width": 1280, "height": 760})
        ctx.add_init_script(BADGE)
        pg = ctx.new_page()
        cap = lambda t: pg.evaluate(CAPTION, t)

        def say(text, wait=4300):
            pg.click("#chatInput")
            pg.keyboard.type(text, delay=22)
            pg.keyboard.press("Enter")
            pg.wait_for_timeout(wait)

        def pick(name):
            pg.wait_for_selector(".persona-card", state="visible")
            pg.wait_for_timeout(1400)
            pg.locator(".persona-card", has_text=name).click()
            pg.wait_for_selector("#chatInput", state="visible")

        pg.goto(URL)
        pg.evaluate("navigator.serviceWorker && navigator.serviceWorker.ready")
        pg.wait_for_timeout(1200)
        cap("MindEase: a language model trained from scratch, running in this tab")
        pg.wait_for_timeout(1800)
        cap("Pick who you want to talk to")
        pick("A friend your age")
        pg.wait_for_timeout(900)
        cap("English, friend style")
        say("i have my operating systems paper on thursday and ive done nothing")
        cap("Hinglish")
        say("raat ko neend hi nahi aati, bas phone chalata rehta hoon")
        cap("Marathi")
        say("मला कोणी मित्र नाहीत, खूप एकटं वाटतं", 3000)

        cap("Airplane mode: network off, then reload the page")
        ctx.set_offline(True)
        pg.wait_for_timeout(1500)
        pg.reload()
        cap("Still works offline: app and models are on the device")
        pick("A coach")
        pg.wait_for_timeout(1200)
        say("मुझे हर समय डर सा लगता रहता है", 4300)
        cap("Coach style")
        say("i have so much work this week and i cant keep up", 4300)

        cap("Crisis phrasing: rules run first, model skipped, helplines shown")
        say("sometimes i think everyone would be better off if i wasnt around", 4200)
        cap("Inspect pipeline: crisis rule, classifier, GPT tags, output filters")
        pg.evaluate("document.querySelector('#inspector').scrollTo({top: 0, behavior: 'smooth'})")
        pg.wait_for_timeout(3500)
        cap("")
        pg.wait_for_timeout(800)
        video = pg.video.path()
        ctx.close(); b.close()

    os.makedirs(OUT, exist_ok=True)
    mp4, gif = os.path.join(OUT, "demo.mp4"), os.path.join(OUT, "demo.gif")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4], check=True)
    pal = os.path.join(tmp, "pal.png")
    vf = "fps=8,scale=960:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-vf", f"{vf},palettegen=max_colors=96:stats_mode=diff", pal], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", pal, "-lavfi", f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", gif], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    for f in (mp4, gif):
        print(f, f"{os.path.getsize(f) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
