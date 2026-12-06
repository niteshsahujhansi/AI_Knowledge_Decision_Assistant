---
title: Laya System 1 Decision API
emoji: 🎯
colorFrom: indigo
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
---

# Laya System 1 Decision API (Free Gradio + ZeroGPU Space)

Hosted non-autoregressive **System 1 decision engine** (`convaiinnovations/laya-typed-decisions`) configured for Hugging Face's **free Gradio SDK + ZeroGPU** tier, exposing both an interactive UI and `POST /v1/decide`.

## Free Deployment Steps on Hugging Face Spaces ($0)

1. Go to https://huggingface.co/new-space
2. Choose:
   - **Space SDK:** `Gradio` → Template: `Blank`
   - **Space hardware:** `ZeroGPU` (**Free**)
   - **License:** `Apache 2.0`
3. Upload the 3 files from `laya_space/` (`README.md`, `requirements.txt`, `app.py`) to the Space repository.
4. *(Optional)* In Space **Settings → Variables and secrets**, add:
   - `LAYA_API_KEY`: any secret token you choose (if set, clients must pass `Authorization: Bearer <token>`).
   - `LAYA_MODEL_NAME`: defaults to `convaiinnovations/laya-typed-decisions` (or `convaiinnovations/laya`).
5. Once the Space status shows **Running**, copy its direct URL (`https://<your-username>-<your-space-name>.hf.space`) and set in `backend/.env`:
   ```env
   SYSTEM1_PROVIDER=laya_cloud
   LAYA_API_URL=https://<your-username>-<your-space-name>.hf.space/v1/decide
   LAYA_API_KEY=<your-optional-token>
   ```
