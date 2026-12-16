---
title: turnline
emoji: 🎙️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Voice agent with a learned end-of-turn detector
---

Copy this file to the Space's `README.md` (the Space needs this front matter; the GitHub README
does not). Set `GROQ_API_KEY` as a Space secret for live replies; without it the Space runs the
keyless demo with recorded replies. Limits per IP and per session are in `turnline/server.py`.
