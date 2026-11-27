# Demo runbook — 17 Nov 2026

Verified end to end on 16 Nov. Everything below runs at **$0.0000**.

---

## 1. Before anyone is watching

Your API is currently running in **LIVE mode**. Stop both servers first:

Press `Ctrl-C` in the terminal running uvicorn, and `Ctrl-C` in the one running pnpm.

Then start them again — **no environment variables**, which is what keeps it free:

```bash
cd ~/Major_Project && .venv/bin/uvicorn adapi.main:app --port 8000
```

```bash
cd ~/Major_Project && pnpm --dir apps/web dev
```

**Check the banner before you share your screen.** Open <http://localhost:3000/console>:

- ✅ `MOCK MODE — no external calls, no spend` → you are safe
- ⚠️ `LIVE MODE — real spend enabled` → stop, you still have the env vars set

`AD_PROVIDER_MODE=mock` is the only switch that matters. Verified: even with the paid
provider names left in the environment, mock mode forces mock providers and the job
prices at $0.0000.

**Pre-warm the pages.** The dev server compiles each page on first visit, which costs a
second or two. Visit all three before the audience arrives, so every click is instant:

- <http://localhost:3000/> — landing
- <http://localhost:3000/console> — the wizard
- <http://localhost:3000/jobs> — the board

---

## 2. The demo path

| Step | Where | What happens |
|---|---|---|
| 1 | <http://localhost:3000/> | Landing page — the claim, the gate, the showcase |
| 2 | `/console` → **Run with synthetic references** | Full pipeline, ~5s, 36 live progress events |
| 3 | Watch the stage list | intake → briefs → images → gate → rank → videos → rank → delivery |
| 4 | `/jobs` → **Replay** on `aurora-reels-v2` | Frozen job, ~4s, no network |
| 5 | Open the finished job | 5 candidates, gate verdicts, both rankings, 3 renders |

**Click Replay on `aurora-reels-v2` — the top card.** Not `aurora-reels` below it.

---

## 3. What is on screen that someone may ask about

All of these are the project reporting honestly. None is a fault.

**"16:9 keeps only 54% of the salient content"** — a real delivery warning on every job.
The reframe to 16:9 pads rather than crops, and it tells you instead of shipping it quietly.

**"Every score on this page is a placeholder"** — the scoring head is a stub. The
*ordering* is what the pipeline produced; the numbers are not trained predictions. The
page says so itself rather than letting a placeholder read as a result.

**"5 check(s) passed, 4 not yet implemented"** — product scale, face identity, product
identity and NSFW do not run yet. A pending check always passes, so it verifies nothing,
and the gate says that out loud.

**"rembg is not installed"** — optional intake dependency. The cutout degrades to
flood-fill by design. **Do not install it tonight.**

**"mock + mock, cost $0.0000 when frozen"** — the frozen bundle is a mock run, so it
demonstrates the machinery rather than real generated advertisements.

---

## 4. If something goes wrong

**Page says "Cannot reach the pipeline at http://localhost:8000"** — the API is not
running, or not on port 8000. Restart it with the command above. It must be port 8000;
the web app has that address compiled in.

**Port already in use** — something is still listening:

```bash
lsof -nP -iTCP:8000 -sTCP:LISTEN
```

**Use `localhost`, never `127.0.0.1`** — the API's CORS rule only allows
`http://localhost:3000`.

**Always `cd ~/Major_Project` first** — storage paths are relative, so from another
directory the media and the golden bundles are not found.

**If a job looks stuck** — just open `/jobs`, it is listed there. Nothing is lost.

---

## 5. Verified on 16 Nov

- 667 Python tests, 121 web tests, ruff, typecheck, production build — all pass
- Demo job completed in 5.3s, $0.0000, media all serving 200
- `aurora-reels-v2` replay: **clean — same ranking, same scores, no spend**, exit 0
- 36 progress events streamed live over 3.9s
- 3 jobs launched at once: all completed, worst 11.5s
- Same Replay clicked twice, and twice at once: all completed
- Budget untouched at $14.53 spent across every rehearsal job
- Videos h264, 9.000s, play with audio; all images and previews fetch 200
