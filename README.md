# Student Dropout Predictor (phone app)

An installable web app (PWA) that runs Kevin Igiraneza's tuned Random Forest (200 trees, max_depth 20, 76.6% test accuracy)
directly on the phone. It works offline once installed, and nothing typed in it leaves the phone.

## Files
- `index.html`: the app (sliders, live prediction, model comparison tab)
- `model-1.json`, `model-2.json`: the 200 trees exported from scikit-learn (split in two halves), plus the 885 test students
- `sw.js`: service worker that saves the app on the phone so it works offline
- `manifest.webmanifest`, `icon-192.png`, `icon-512.png`: name and icon for the home screen

## Put it online for free with GitHub Pages
1. Create a new public repository on github.com, for example `dropout-app`.
2. Click **Add file → Upload files** and drag in every file from this folder. Commit.
3. Go to **Settings → Pages**, set Source to **Deploy from a branch**, branch **main**, folder **/ (root)**, then Save.
4. After about a minute the app is live at `https://YOUR-USERNAME.github.io/dropout-app/`.

## Install it on your phone
- **Android (Chrome):** open the link, then tap **Install app** in the app, or menu ⋮ → **Add to Home screen**.
- **iPhone (Safari):** open the link, tap **Share** → **Add to Home Screen**.

## How the model got into the browser
`train.py` repeats the notebook (same one-hot encoding, `train_test_split(test_size=0.2, random_state=42, stratify=y)`,
`RandomForestClassifier(n_estimators=200, max_depth=20, max_features="sqrt", random_state=42)`, the settings chosen by cross-validation in Step 10), then writes each tree's split features, thresholds and leaves
to `model-1.json` and `model-2.json` (100 trees each). The app walks the trees the same way scikit-learn does (comparing values as 32-bit floats), so its
probabilities match `predict_proba` for all 885 test students.

If you change the model in the notebook, run `python3 train.py data.csv` and upload the two new model files.
Also change `CACHE_NAME` in `sw.js` (for example to `dropout-app-v4`) so installed phones download the new model.

## Tests
`tests/app_tests.py` checks the app in headless Chrome at phone size: the browser forest against scikit-learn on all
885 test students, real students end to end, input validation, the what-if suggestions, offline use and installability,
plus load time and prediction speed (also on a simulated phone: 4G and a 4x slower CPU).

```
pip install playwright && playwright install chromium
python3 tests/app_tests.py .
```

Results are saved to `tests/app_test_results.json`. Last run: 20 passed, 1 failed (for 26 of 284 real dropouts, passing
2 more 2nd-semester courses raises the predicted risk, because random forests are not forced to be monotonic).
