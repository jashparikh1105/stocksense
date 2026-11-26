# Deployment and GitHub guide

This guide takes you from the project folder on your laptop to:

1. a **public GitHub repository** with a clean README, passing CI badge and screenshots, and
2. a **live web app** at `https://<your-name>-stocksense.streamlit.app` that admissions reviewers can click.

Total time: about 45 minutes the first time. No paid services are needed.

---

## Part 0 · One-time setup on your laptop

| Tool | Get it | Check it works |
|---|---|---|
| Python 3.11 or 3.12 | https://www.python.org/downloads/ (Windows: tick **"Add python.exe to PATH"**) | `python --version` |
| Git | https://git-scm.com/downloads | `git --version` |
| GitHub account | https://github.com/signup (use a professional username, e.g. `firstname-lastname`) | - |
| VS Code (optional) | https://code.visualstudio.com | - |

Tell Git who you are (once per computer). Use the same email as your GitHub account:

```bash
git config --global user.name "Your Full Name"
git config --global user.email "you@example.com"
git config --global init.defaultBranch main
```

---

## Part 1 · Run it locally first

Unzip `stocksense.zip`, open a terminal **inside the `stocksense` folder**, then:

```bash
# 1. Create an isolated environment
python -m venv .venv

# 2. Activate it
#    macOS / Linux:
source .venv/bin/activate
#    Windows (PowerShell):
.venv\Scripts\Activate.ps1
#    (If PowerShell blocks it: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)

# 3. Install dependencies (takes 2-4 minutes)
pip install -r requirements.txt

# 4. Run the tests (should say "29 passed")
pip install pytest
pytest -q

# 5. Start the app
streamlit run app.py
```

Your browser opens at http://localhost:8501. Click **Load demo data**. The first forecast takes 15-30 seconds,
then it's cached. Press `Ctrl+C` in the terminal to stop.

---

## Part 2 · Personalise before publishing (5 minutes)

Search the project for `YOUR_` and replace each placeholder:

| File | Replace |
|---|---|
| `README.md` | `YOUR_GITHUB_USERNAME`, `YOUR-APP-NAME`, `YOUR NAME`, LinkedIn / portfolio links |
| `LICENSE` | `YOUR NAME` |
| `stocksense/ui.py` | the sidebar link `https://github.com/` → your repo URL |

In VS Code: `Ctrl+Shift+F` (Windows) or `Cmd+Shift+F` (Mac), search `YOUR_`.

> You'll know your Streamlit URL only after Part 4. Come back and update the README badge then.

---

## Part 3 · Put it on GitHub

### Option A: command line (recommended, it's what engineers do)

1. Go to https://github.com/new
   * **Repository name:** `stocksense`
   * **Description:** `Inventory & procurement optimizer for small businesses: demand forecasting, (s,Q) policy, MILP purchase optimization and Monte Carlo what-if simulation.`
   * **Public**
   * **Do NOT** tick "Add a README", ".gitignore" or "license" (the project already has them)
   * Click **Create repository**

2. In your terminal, inside the `stocksense` folder:

```bash
git init
git add .
git commit -m "StockSense v1.0: forecasting, inventory policy, MILP optimizer, Monte Carlo simulator"
git branch -M main
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/stocksense.git
git push -u origin main
```

3. **Authentication.** GitHub no longer accepts your account password on the command line. Use one of these:
   * **Easiest:** install GitHub CLI (https://cli.github.com), run `gh auth login`, choose *GitHub.com → HTTPS → Login with a web browser*, then repeat `git push`.
   * **Or** use a Personal Access Token: GitHub → Settings → Developer settings → Personal access tokens →
     *Fine-grained tokens* → Generate (give it *Contents: Read and write* on this repo). Paste the token when asked for a password.
   * On Windows, *Git Credential Manager* (bundled with Git for Windows) usually opens a browser login automatically.

4. Refresh your GitHub page: the README with screenshots should render.

### Option B: GitHub Desktop (no command line)

1. Install https://desktop.github.com and sign in.
2. *File → Add local repository* → choose the `stocksense` folder → it offers to "create a repository" → **Create**.
3. Commit message: `StockSense v1.0` → **Commit to main**.
4. **Publish repository** → untick "Keep this code private" → **Publish**.

### Make the repo look professional

On your repo page, click the ⚙️ next to **About** (right side):
* **Website:** your Streamlit URL (after Part 4)
* **Topics:** `operations-research` `inventory-management` `supply-chain` `demand-forecasting` `optimization`
  `linear-programming` `monte-carlo-simulation` `streamlit` `python` `xgboost`

Then:
* **Pin it** to your profile: your GitHub profile → *Customize your pins* → select `stocksense`.
* **Check CI:** the *Actions* tab should show a green ✓ within ~5 minutes (tests run on Python 3.11 and 3.12). The badge in the README turns green too.
* **Create a release:** right side → *Releases* → *Create a new release* → tag `v1.0.0` → title `StockSense v1.0` → Publish.

### Everyday workflow after changes

```bash
git add .
git commit -m "Describe what you changed"
git push
```

The live app redeploys automatically within a minute of each push.

> **Never commit your father's real data to a public repo.** `.gitignore` already excludes `data/private/` and
> `*.private.csv`. Keep real files there, or just upload them through the app, which doesn't store them.

---

## Part 4 · Deploy live on Streamlit Community Cloud (free, recommended)

1. Go to https://share.streamlit.io and **Continue with GitHub**. Authorise Streamlit to read your repositories.
2. Click **Create app** (top right) → **Deploy a public app from GitHub**.
3. Fill in:
   * **Repository:** `YOUR_GITHUB_USERNAME/stocksense`
   * **Branch:** `main`
   * **Main file path:** `app.py`
   * **App URL:** choose something clean, e.g. `yourname-stocksense` → `https://yourname-stocksense.streamlit.app`
4. Click **Advanced settings** → **Python version: 3.12** → Save.
   (You can't change the Python version after deploying without deleting and redeploying, so set it now.)
5. Click **Deploy**. The first build installs dependencies and takes 3-6 minutes. Watch the log on the right.
6. When it loads, click **Load demo data** and visit every page once.

Now go back to Part 2 and put the real URL in the README badge, then `git push`.

**Good to know**

* Free apps **sleep after a period of inactivity**. The first visitor sees a "wake up" button and waits about 30 seconds.
  Before sending your application, or an interview, open the app yourself to wake it.
* Resources are limited (about 1 GB RAM). StockSense is built for this: models fit in parallel, results are cached,
  and the simulation is vectorised. With your own data, keep to a few hundred items for a snappy demo.
* Logs: app menu (⋮ bottom right on the app, or *Manage app* in the workspace) → shows errors if a deploy fails.

### Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError` in the deploy log | The package is missing from `requirements.txt`. Add it, push, and the app rebuilds. |
| "Error installing requirements" | Usually a Python version mismatch. Delete the app and redeploy with Python 3.12. |
| App shows old code | Manage app → ⋮ → **Reboot app**. |
| Forecast page slow on first load | Normal (7 models are back-tested). Subsequent loads are cached. For huge datasets use the *Forecast settings* to deselect ARIMA/ETS. |
| `git push` rejected (non-fast-forward) | `git pull --rebase origin main`, then `git push`. |

---

## Part 5 · Alternatives (optional)

### Hugging Face Spaces (Docker)

Hugging Face no longer offers a built-in Streamlit option. Streamlit apps run through **Docker**, and this repo
includes a ready `Dockerfile`.

1. https://huggingface.co/new-space → name `stocksense` → **SDK: Docker** → *Blank* → Public → Create.
2. Clone the Space, copy all project files in, and **add this block to the very top of `README.md`** (Spaces reads its config from it):

   ```yaml
   ---
   title: StockSense
   emoji: 📦
   colorFrom: blue
   colorTo: indigo
   sdk: docker
   app_port: 8501
   pinned: false
   ---
   ```
3. `git add . && git commit -m "Deploy" && git push`. The Space builds the container (5-10 minutes).

*Tip: keep that YAML header only in the Space's copy, not in your GitHub README.*

### Render (Docker)

1. https://render.com → New → **Web Service** → connect your GitHub repo.
2. Runtime: **Docker** (it detects the `Dockerfile`). Instance type: Free.
3. Create. Render sets `$PORT` automatically and the Dockerfile respects it.
Free Render services also sleep when idle.

### Run with Docker locally

```bash
docker build -t stocksense .
docker run -p 8501:8501 stocksense
```

---

## Part 6 · Showcasing it in your application

* **CV line** (projects section): *StockSense: inventory and procurement optimizer (Python, OR-Tools, XGBoost,
  Streamlit). Live: yourname-stocksense.streamlit.app · GitHub: github.com/you/stocksense*
* Record a **90-second Loom/screen video**: load data → forecast leaderboard → explain one item's reorder point →
  optimizer vs rule of thumb → supplier-delay simulation. Link it in the README under the title.
* Add the repo and live link to your **LinkedIn → Featured** section.
* After the pilot, add a **"Pilot results"** section to the README with the real numbers (see `PILOT_GUIDE.md`).
