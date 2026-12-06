"""Runs public/bench.html in headless Chromium under several device profiles and saves the results.

    npm run dev:mock &            # serves public/ on :3000 (or set BENCH_URL)
    python eval/bench/run_bench.py

Profiles are EMULATION on whatever machine runs this: CPU slowdown via the DevTools protocol and
network shaping. They are not a substitute for a real phone; open /bench.html on the device for that.
"""
import json, os, platform, subprocess, sys
from playwright.sync_api import sync_playwright

URL = os.environ.get("BENCH_URL", "http://localhost:3000/bench.html?auto")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
# Lighthouse's mobile profile: 4x CPU slowdown, 150 ms RTT, 1.6 Mbps down / 750 kbps up ("Slow 4G")
PROFILES = {
    "desktop (no throttling)": dict(cpu=1, net=None, mobile=False),
    "mid-range Android, emulated (4x CPU, Slow 4G)": dict(cpu=4, net=dict(latency=150, down=1.6e6 / 8, up=750e3 / 8), mobile=True),
    "low-end Android, emulated (6x CPU, Slow 4G)": dict(cpu=6, net=dict(latency=150, down=1.6e6 / 8, up=750e3 / 8), mobile=True),
}

def cpu_name():
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        return platform.processor()

def main():
    res = {"host_cpu": cpu_name(), "host_cores": os.cpu_count(), "url": URL, "runs": {}}
    with sync_playwright() as p:
        b = p.chromium.launch()
        res["browser"] = f"Chromium {b.version} (headless)"
        for name, prof in PROFILES.items():
            ctx = b.new_context(viewport={"width": 412, "height": 915} if prof["mobile"] else {"width": 1280, "height": 800},
                                is_mobile=prof["mobile"], has_touch=prof["mobile"], device_scale_factor=2.6 if prof["mobile"] else 1)
            page = ctx.new_page()
            cdp = ctx.new_cdp_session(page)
            cdp.send("Network.enable")
            if prof["cpu"] > 1:
                cdp.send("Emulation.setCPUThrottlingRate", {"rate": prof["cpu"]})
            if prof["net"]:
                n = prof["net"]
                cdp.send("Network.emulateNetworkConditions", {"offline": False, "latency": n["latency"], "downloadThroughput": n["down"], "uploadThroughput": n["up"]})
            page.goto(URL)
            page.wait_for_function("window.__bench", timeout=600_000)
            r = page.evaluate("window.__bench")
            res["runs"][name] = r
            s, c, w = r["steady"], r["cold"], r["warm"]
            print(f"{name}\n  cold: {c['bytes']/1e6:.2f} MB, dl {c['download_ms']:.0f} ms, init {c['init_ms']:.0f} ms, page->first token {c['time_to_first_token_ms']:.0f} ms"
                  f"\n  warm: dl {w['download_ms']:.0f} ms, init {w['init_ms']:.0f} ms, page->first token {w['time_to_first_token_ms']:.0f} ms"
                  f"\n  steady: first token p50 {s['first_token_ms_p50']:.0f} / p95 {s['first_token_ms_p95']:.0f} ms, reply p50 {s['total_ms_p50']:.0f} ms, {s['tok_per_s_p50']:.0f} tok/s, heap {r['heap_mb']['after_runs']:.1f} MB, external requests {len(r['network'])}")
            ctx.close()
        b.close()
    json.dump(res, open(OUT, "w"), indent=1)
    print("saved", OUT)

if __name__ == "__main__":
    main()
