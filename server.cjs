require("dotenv").config();
const express = require("express");
const cors = require("cors");
const multer = require("multer");
const path = require("path");
const fs = require("fs");
const OpenAI = require("openai");
const chatRoutes = require("./routes/chat");
const toolsRoutes = require("./routes/tools");

const app = express();
const PORT = process.env.PORT || 3000;
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 }
});

app.use(cors());
app.use(express.json({ limit: "20mb" }));
app.use(express.urlencoded({ extended: true, limit: "20mb" }));
app.use(express.static(path.join(__dirname, "public")));

app.get("/api/health", (_req, res) => {
  res.json({
    ok: true,
    providers: {
      groq: Boolean(process.env.GROQ_API_KEY),
      openai: Boolean(process.env.OPENAI_API_KEY),
      tavily: Boolean(process.env.TAVILY_API_KEY),
      huggingface: Boolean(process.env.HF_TOKEN)
    },
    note: "Only configured providers are available. API keys stay on the server."
  });
});

app.use("/api", chatRoutes({ upload }));
app.use("/api", toolsRoutes({ upload }));

// Image generation endpoint (separate from the existing frontend's /api/image edit route).
app.post("/api/image/generate", async (req, res) => {
  if (!process.env.OPENAI_API_KEY) {
    return res.status(503).json({ error: "OPENAI_API_KEY is required for image generation." });
  }
  try {
    const client = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
    const prompt = String(req.body?.prompt || "").trim();
    if (!prompt) return res.status(400).json({ error: "prompt is required" });
    const result = await client.images.generate({
      model: process.env.OPENAI_IMAGE_MODEL || "gpt-image-1",
      prompt,
      size: "1024x1024"
    });
    const b64 = result.data?.[0]?.b64_json;
    if (!b64) throw new Error("Image provider returned no image data.");
    res.json({ image: `data:image/png;base64,${b64}` });
  } catch (err) {
    res.status(502).json({ error: err.message || "Image generation failed." });
  }
});

// Realtime voice client-secret endpoint. The secret is short-lived; the API key is never sent.
app.post("/api/voice/session", async (_req, res) => {
  if (!process.env.OPENAI_API_KEY) {
    return res.status(503).json({ error: "OPENAI_API_KEY is required for Realtime voice." });
  }
  try {
    const response = await fetch("https://api.openai.com/v1/realtime/client_secrets", {
      method: "POST",
      headers: {
        Authorization: `Bearer ${process.env.OPENAI_API_KEY}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        session: {
          type: "realtime",
          model: process.env.OPENAI_REALTIME_MODEL || "gpt-realtime",
          audio: { output: { voice: process.env.OPENAI_REALTIME_VOICE || "marin" } }
        }
      })
    });
    const data = await response.json();
    if (!response.ok) return res.status(response.status).json({ error: data.error?.message || "Realtime session creation failed." });
    res.json(data);
  } catch (err) {
    res.status(502).json({ error: err.message || "Voice session failed." });
  }
});

app.get("*", (req, res, next) => {
  if (req.path.startsWith("/api/")) return next();
  res.sendFile(path.join(__dirname, "public", "index.html"));
});

app.listen(PORT, () => console.log(`RAM GPT backend listening on ${PORT}`));
