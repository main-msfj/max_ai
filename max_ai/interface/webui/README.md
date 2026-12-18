# Web UI

max_ai's web interface: sidebar, conversation, Settings, the workspace panel (Files, Git, Preview) and the
terminal.

## With an agent

```python
from max_ai.interface.server import serve_web

serve_web(agent)  # then open http://127.0.0.1:8765
```

`serve_web` (in `interface/server/web.py`) answers what the agent has: the conversations, a message and its
events, a stop, the approvals, the answers to `ask_user` and to a plan, and the files of the sandbox. Every other
route answers 404 `not_here`, and `mock.js` answers it with example data (Git, the terminal, Settings...).

## Without an agent

```bash
cd max_ai/interface/webui
python -m http.server 8765
```

`mock.js` answers everything with example data. Its terminal answers `ls`, `pwd` and `cat <file>`.

## Where it comes from

Adapted from the web interface of [Freehand](https://github.com/microsoft/FreeHand) (commit `5f69ac9`), MIT
License, Copyright (c) Microsoft Corporation: see `LICENSE-freehand`. Its third-party parts (file and model icons)
keep their own licenses: see `THIRD_PARTY_NOTICES.md` and `file-icons.LICENSE`.

What was changed:

- The Freehand name, logos, opening animation and tagline were removed; the name in the texts is now max_ai.
- `auth.js` was left out (there is no sign-in yet); `mock.js` and `events.js` (the cards for calls that wait,
  the list of todos and the harness's notes) were added.

## The backend

The page's requests are in `app.js` (`api()`), `workbench.js` (`request()`, `post()`), `state.js` and one
`EventSource` per open session (`/api/sessions/<id>/events`). `mock.js` holds every route the page uses with the
shape of its answer: a route moves to `web.py` when max_ai has what it shows.
