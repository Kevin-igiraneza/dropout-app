"""
Functional, integration and performance tests for the Student Dropout Predictor web app.

Runs the app in headless Chrome at a phone screen size (390 x 844) and records, for every test,
what was checked, the measured result and whether it passed. Results are written to
app_test_results.json for the report (template sections 2.7.2, 2.7.3 and 3.5).

Usage (from the repository folder):
    pip install playwright && playwright install chromium
    python3 tests/app_tests.py .
Set CHROME_PATH to use an installed Chrome instead of Playwright's Chromium.
"""
import json
import os
import statistics
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

APP_FOLDER = sys.argv[1]
PORT = 8790
CHROME_PATH = os.environ.get("CHROME_PATH")   # None = Playwright's own Chromium
BASE_URL = f"http://localhost:{PORT}/index.html"

results = []          # one dictionary per test, in the order they run


def record(area, test_name, result, passed, criterion):
    """
    Stores one test outcome and prints it.

    @param area       group shown in the report table (e.g. "Input validation")
    @param test_name  what was tested
    @param result     what was measured or observed
    @param passed     True / False (None for measurements without a pass rule)
    @param criterion  the rule used to decide pass or fail
    """
    results.append({"area": area, "test": test_name, "result": result,
                    "passed": passed, "criterion": criterion})
    status = "PASS" if passed else ("FAIL" if passed is False else "INFO")
    print(f"[{status}] {area} | {test_name} | {result}")


def wait_for_model(page):
    """
    Waits until the app has downloaded both model files and shown its first prediction.

    The app keeps its variables private (all code is inside one { } block), but its functions
    (predict, render, onEdit, setMode) are reachable. So the tests load the same two model files
    themselves and store them, with a column-name lookup, in window.__app.
    """
    page.wait_for_function("document.getElementById('verdict').textContent !== 'Loading model…'", timeout=120000)
    page.evaluate("""async () => {
        const first = await (await fetch('model-1.json')).json(), second = await (await fetch('model-2.json')).json();
        first.trees = first.trees.concat(second.trees);
        const rawIndex = {}; first.raw_columns.forEach((c, i) => rawIndex[c] = i);
        // sliders on screen: id "s<column position>"
        const sliderColumns = [...document.querySelectorAll('input[type=range]')].map(el => first.raw_columns[parseInt(el.id.slice(1))]);
        window.__app = {model: first, rawIndex, sliderColumns};
    }""")


# Serve the app folder locally (a service worker needs http://localhost or https)
server = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT)], cwd=APP_FOLDER,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)

try:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=CHROME_PATH, args=["--no-sandbox"])
        context = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        page = context.new_page()
        page_errors = []
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.goto(BASE_URL)
        wait_for_model(page)

        # ------------------------------------------------------------------ 1. Model correctness
        # Compare the app's JavaScript forest with scikit-learn's predict_proba, stored (rounded to
        # 3 decimals) for every one of the 885 test students when the model was exported.
        comparison = page.evaluate("""() => {
            let sameClass = 0, maxDifference = 0;
            for (const s of __app.model.students) {
                const p = predict(s.raw);
                const appClass = p.indexOf(Math.max(...p)), sklearnClass = s.p.indexOf(Math.max(...s.p));
                if (appClass === sklearnClass) sameClass++;
                p.forEach((v, k) => maxDifference = Math.max(maxDifference, Math.abs(v - s.p[k])));
            }
            return {n: __app.model.students.length, sameClass, maxDifference, trees: __app.model.trees.length};
        }""")
        record("Model correctness", f"App vs scikit-learn on all {comparison['n']} test students",
               f"same class for {comparison['sameClass']}/{comparison['n']}; max probability difference "
               f"{comparison['maxDifference']:.4f}",
               comparison["sameClass"] == comparison["n"] and comparison["maxDifference"] <= 0.0006,
               "100% same class and difference ≤ 0.0006 (stored values are rounded to 3 decimals)")
        record("Model correctness", "All trees loaded from the two model files",
               f"{comparison['trees']} trees", comparison["trees"] == 200, "200 trees")

        accuracy = page.evaluate("""() => {
            let correct = 0;
            for (const s of __app.model.students) { const p = predict(s.raw); if (p.indexOf(Math.max(...p)) === s.actual) correct++; }
            return correct / __app.model.students.length;
        }""")
        record("Model correctness", "Test accuracy computed inside the browser",
               f"{accuracy:.3f}", abs(accuracy - 0.766) < 0.0006, "equals notebook Step 10 (0.766)")

        # ------------------------------------------------------------------ 2. End-to-end prediction
        def show_real_student(number_text):
            """Types a student number in the app the way a user would and returns what is shown."""
            page.click("#modeReal")
            page.fill("#stuNum", number_text)
            page.dispatch_event("#stuNum", "change")
            page.wait_for_timeout(200)
            return {"number": page.input_value("#stuNum"), "verdict": page.inner_text("#verdict"),
                    "actual": page.inner_text("#actual"), "dropout": page.inner_text("#pD"),
                    "graduate": page.inner_text("#pG")}

        shown = show_real_student("344")
        record("End-to-end prediction", "Real dropout student #344 (UI path)",
               f"{shown['verdict']}, Dropout {shown['dropout']}; {shown['actual']}",
               shown["verdict"] == "High dropout risk" and "DROPOUT" in shown["actual"],
               "shows 'High dropout risk' for a student who really dropped out")
        shown = show_real_student("125")
        record("End-to-end prediction", "Real graduate student #125 (UI path)",
               f"{shown['verdict']}, Graduate {shown['graduate']}; {shown['actual']}",
               shown["verdict"] == "Likely to graduate" and "GRADUATE" in shown["actual"],
               "shows 'Likely to graduate' for a student who really graduated")

        sums = page.evaluate("""() => {
            let worst = 0;
            for (const s of __app.model.students) {
                const p = predict(s.raw); worst = Math.max(worst, Math.abs(p[0] + p[1] + p[2] - 1));
            }
            return worst;
        }""")
        record("End-to-end prediction", "Probabilities add up to 100% (all 885 students)",
               f"largest deviation {sums:.2e}", sums <= 1e-4,
               "|P(D)+P(E)+P(G) − 1| ≤ 0.0001 (train.py stores leaf probabilities to 4 decimals; "
               "the screen shows whole percentages)")

        # ------------------------------------------------------------------ 3. Input validation
        for typed, expected, label in [("-5", "0", "negative number"), ("9999", "884", "number too large"),
                                       ("", "0", "empty box"), ("12.7", "13", "decimal number")]:
            shown = show_real_student(typed)
            record("Input validation", f"Student number: {label} ('{typed}')",
                   f"corrected to {shown['number']}, no error", shown["number"] == expected,
                   f"clamped/rounded to {expected}")

        slider_check = page.evaluate("""() => {
            const problems = [];
            for (const col of __app.sliderColumns) {
                const el = document.getElementById('s' + __app.rawIndex[col]);
                const [lo, hi] = __app.model.ranges[col];
                if (parseFloat(el.min) !== lo || parseFloat(el.max) !== hi) problems.push(col);
                el.value = hi + 1000; if (parseFloat(el.value) > hi) problems.push(col + ' accepts too high');
                el.value = lo - 1000; if (parseFloat(el.value) < lo) problems.push(col + ' accepts too low');
            }
            return {count: __app.sliderColumns.length, problems};
        }""")
        record("Input validation", "Sliders limited to the dataset's real min–max",
               f"{slider_check['count']} sliders, {len(slider_check['problems'])} problems",
               not slider_check["problems"], "every slider's range equals the data range and rejects values outside it")

        consistency = page.evaluate("""() => {
            setMode('typical');
            onEdit('Curricular units 2nd sem (enrolled)', 3);
            onEdit('Curricular units 2nd sem (approved)', 8);   // pass more than enrolled
            const slider = col => parseFloat(document.getElementById('s' + __app.rawIndex[col]).value);   // render() copies the student into the sliders
            const e = slider('Curricular units 2nd sem (enrolled)'), a = slider('Curricular units 2nd sem (approved)');
            return {enrolled: e, approved: a};
        }""")
        record("Input validation", "Cannot pass more courses than enrolled",
               f"after setting passed = 8 with enrolled = 3: enrolled = {consistency['enrolled']}, passed = {consistency['approved']}",
               consistency["approved"] <= consistency["enrolled"], "passed ≤ enrolled is kept automatically")

        # ------------------------------------------------------------------ 4. What-if explanations
        what_if = page.evaluate("""() => {
            // Real dropouts that the app can help: does passing more 2nd-semester courses lower their risk?
            let checked = 0, lowered = 0;
            for (const s of __app.model.students) {
                if (s.actual !== 0) continue;
                const a = __app.rawIndex['Curricular units 2nd sem (approved)'], e = __app.rawIndex['Curricular units 2nd sem (enrolled)'], g = __app.rawIndex['Curricular units 2nd sem (grade)'];
                const before = predict(s.raw)[0];
                const better = s.raw.slice(); better[a] += 2; better[e] = Math.max(better[e], better[a]); better[g] = Math.max(better[g], 12);
                checked++; if (predict(better)[0] <= before) lowered++;
            }
            return {checked, lowered};
        }""")
        record("What-if explanations", "Passing 2 more 2nd-sem courses (real dropouts)",
               f"risk went down or stayed equal for {what_if['lowered']}/{what_if['checked']} students",
               what_if["lowered"] / what_if["checked"] >= 0.95,
               "≥ 95% of cases move in the expected direction (trees are not forced to be monotonic)")

        # ------------------------------------------------------------------ 5. PWA: manifest, offline
        manifest = page.evaluate("async () => (await fetch('manifest.webmanifest')).json()")
        icons_ok = all(page.evaluate(f"async () => (await fetch('{icon['src']}')).ok") for icon in manifest["icons"])
        record("Installable app (PWA)", "Manifest and icons",
               f"name '{manifest['short_name']}', display {manifest['display']}, {len(manifest['icons'])} icons load",
               manifest["display"] == "standalone" and icons_ok, "standalone display and every icon loads")

        page.reload(); wait_for_model(page)      # second load: the service worker now controls the page
        controlled = page.evaluate("navigator.serviceWorker.controller !== null")
        context.set_offline(True)
        page.reload()
        try:
            wait_for_model(page)
            offline_verdict = page.inner_text("#verdict")
        except Exception as error:
            offline_verdict = f"failed: {error}"
        context.set_offline(False)
        record("Installable app (PWA)", "Works offline after the first visit",
               f"service worker active: {controlled}; offline reload shows '{offline_verdict}'",
               controlled and not offline_verdict.startswith("failed"), "app and model load with no network")

        saved = page.evaluate("JSON.parse(localStorage.getItem('dropoutApp'))")
        record("Installable app (PWA)", "Remembers the last student after reopening",
               f"saved mode '{saved.get('mode') if saved else None}'", saved is not None, "state is saved on the device")

        record("Errors", "JavaScript errors during all tests", f"{len(page_errors)} errors", not page_errors, "0 errors")
        browser.close()

        # ------------------------------------------------------------------ 6. Performance
        sizes = {name: os.path.getsize(os.path.join(APP_FOLDER, name)) for name in
                 ["index.html", "model-1.json", "model-2.json", "sw.js", "manifest.webmanifest", "icon-192.png", "icon-512.png"]}
        total_megabytes = sum(sizes.values()) / 1048576
        record("Performance", "Total download size (first visit)",
               f"{total_megabytes:.2f} MB (model {(sizes['model-1.json'] + sizes['model-2.json']) / 1048576:.2f} MB)", None, "measured")

        # Simulated mid-range phone: 4x slower CPU and a 4G-like connection (9 Mbit/s down, 40 ms latency)
        def timed_load(network, cpu_slowdown, repetitions=5):
            """
            Measures how long the app takes until the first prediction is shown.

            @param network       None for no limit, or dict(download_bits_per_s, latency_ms)
            @param cpu_slowdown  CPU throttling factor (1 = this machine's speed)
            @param repetitions   number of fresh loads to average
            @return              (first-visit times in ms, cached-visit times in ms)
            """
            first_visits, cached_visits = [], []
            for _ in range(repetitions):
                browser_ = playwright.chromium.launch(executable_path=CHROME_PATH, args=["--no-sandbox"])
                context_ = browser_.new_context(viewport={"width": 390, "height": 844})
                page_ = context_.new_page()
                cdp = context_.new_cdp_session(page_)
                cdp.send("Emulation.setCPUThrottlingRate", {"rate": cpu_slowdown})
                if network:
                    cdp.send("Network.enable")
                    cdp.send("Network.emulateNetworkConditions", {"offline": False, "latency": network["latency_ms"],
                             "downloadThroughput": network["download_bits_per_s"] / 8, "uploadThroughput": 375000})
                for visits in (first_visits, cached_visits):
                    start = time.perf_counter()
                    page_.goto(BASE_URL) if visits is first_visits else page_.reload()
                    wait_for_model(page_)
                    visits.append((time.perf_counter() - start) * 1000)
                browser_.close()
            return first_visits, cached_visits

        for label, network, cpu in [("Laptop, no network limit", None, 1),
                                    ("Simulated phone: 4G + 4x slower CPU", {"download_bits_per_s": 9_000_000, "latency_ms": 40}, 4)]:
            first, cached = timed_load(network, cpu)
            record("Performance", f"Time to first prediction, first visit ({label})",
                   f"median {statistics.median(first):.0f} ms (min {min(first):.0f}, max {max(first):.0f}, n = {len(first)})",
                   None, "measured")
            record("Performance", f"Time to first prediction, reopening ({label})",
                   f"median {statistics.median(cached):.0f} ms (min {min(cached):.0f}, max {max(cached):.0f}, n = {len(cached)})",
                   None, "measured")

        # Prediction speed: how long one run of all 200 trees takes (what happens on every slider move)
        browser = playwright.chromium.launch(executable_path=CHROME_PATH, args=["--no-sandbox"])
        for label, cpu in [("laptop", 1), ("simulated phone, 4x slower CPU", 4)]:
            page = browser.new_page()
            cdp = page.context.new_cdp_session(page)
            cdp.send("Emulation.setCPUThrottlingRate", {"rate": cpu})
            page.goto(BASE_URL); wait_for_model(page)
            timing = page.evaluate("""() => {
                const times = [];
                for (let i = 0; i < 2000; i++) {
                    const s = __app.model.students[i % __app.model.students.length].raw;
                    const t0 = performance.now(); predict(s); times.push(performance.now() - t0);
                }
                times.sort((a, b) => a - b);
                const t0 = performance.now(); render(); const renderTime = performance.now() - t0;
                return {median: times[1000], p95: times[1900], renderTime,
                        heap: performance.memory ? performance.memory.usedJSHeapSize : null};
            }""")
            record("Performance", f"One prediction, 200 trees ({label})",
                   f"median {timing['median']:.3f} ms, 95th percentile {timing['p95']:.3f} ms (n = 2,000)",
                   timing["p95"] < 100, "< 100 ms feels instant when moving a slider")
            record("Performance", f"Full screen update on a slider move, incl. 5 what-if predictions ({label})",
                   f"{timing['renderTime']:.1f} ms", timing["renderTime"] < 100, "< 100 ms")
            if timing["heap"]:
                record("Performance", f"JavaScript memory after loading ({label})",
                       f"{timing['heap'] / 1048576:.1f} MB", None, "measured")
            page.close()
        browser.close()
finally:
    server.terminate()

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_test_results.json"), "w") as output_file:
    json.dump(results, output_file, indent=1, ensure_ascii=False)
passed = sum(r["passed"] is True for r in results)
failed = sum(r["passed"] is False for r in results)
print(f"\n{passed} passed, {failed} failed, {len(results) - passed - failed} measurements")
