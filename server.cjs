require("dotenv").config();
const path = require("path");
const express = require("express");
const cors = require("cors");
const multer = require("multer");

const app = express();
const PORT = process.env.PORT || 3000;

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 12 * 1024 * 1024 }
});

app.use(cors());
app.use(express.json({ limit: "15mb" }));
app.use(express.urlencoded({ extended: true, limit: "15mb" }));
app.use(express.static(path.join(__dirname, "public")));

app.get("/api/health", (req, res) => {
  res.json({
    ok: true,
    hasGroqKey: Boolean(process.env.GROQ_API_KEY),
    hasHfToken: Boolean(process.env.HF_TOKEN)
  });
});

function writeSse(res, payload) {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

function extractText(obj) {
  if (!obj || typeof obj !== "object") return "";
  if (obj.error) {
    throw new Error(typeof obj.error === "string" ? obj.error : (obj.error.message || "Groq API error"));
  }
  const choice = obj.choices?.[0];
  if (!choice) return "";
  if (typeof choice.delta?.content === "string") return choice.delta.content;
  if (Array.isArray(choice.delta?.content)) {
    return choice.delta.content.map(p => (typeof p === "string" ? p : (p?.text || ""))).join("");
  }
  if (typeof choice.delta?.text === "string") return choice.delta.text;
  if (typeof choice.text === "string") return choice.text;
  if (typeof choice.message?.content === "string") return choice.message.content;
  return "";
}

app.post("/api/chat", upload.single("image"), async (req, res) => {
  const apiKey = process.env.GROQ_API_KEY;
  if (!apiKey) {
    return res.status(500).json({ error: "GROQ_API_KEY is missing on server." });
  }

  let prompt = String(req.body?.prompt || "").trim();
  let history = [];

  if (typeof req.body?.messages === "string" && req.body.messages.trim()) {
    try {
      const parsed = JSON.parse(req.body.messages);
      if (Array.isArray(parsed)) history = parsed;
    } catch (_) {}
  } else if (Array.isArray(req.body?.messages)) {
    history = req.body.messages;
  }

  const systemMsg = {
    role: "system",
    content: "You are RAM GPT, a helpful, direct, and clear AI assistant created by Ram Bhai. Reply in the same language and script style as the user."
  };

  const formattedHistory = history
    .filter(m => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string" && m.content.trim())
    .slice(-10)
    .map(m => ({ role: m.role, content: m.content.trim() }));

  let userContent = prompt || "Hello";
  let modelName = process.env.GROQ_CHAT_MODEL || "llama-3.3-70b-versatile";

  if (req.file && req.file.buffer) {
    modelName = process.env.GROQ_VISION_MODEL || "meta-llama/llama-4-scout-17b-16e-instruct";
    const mime = req.file.mimetype || "image/jpeg";
    const base64Url = `data:${mime};base64,${req.file.buffer.toString("base64")}`;
    userContent = [
      { type: "text", text: prompt || "Is image ko samajh kar madad karein." },
      { type: "image_url", image_url: { url: base64Url } }
    ];
  }

  const messages = [systemMsg, ...formattedHistory, { role: "user", content: userContent }];

  res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("Connection", "keep-alive");
  res.flushHeaders?.();

  const controller = new AbortController();
  req.on("close", () => controller.abort());

  try {
    const groqRes = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`
      },
      body: JSON.stringify({
        model: modelName,
        messages,
        stream: true,
        temperature: 0.7
      })
    });

    const rawText = await groqRes.text().catch(() => "");

    if (!groqRes.ok) {
      let msg = rawText || "Groq request failed";
      try {
        const errJson = JSON.parse(rawText);
        msg = errJson.error?.message || errJson.error || msg;
      } catch (_) {}
      writeSse(res, { error: String(msg).slice(0, 300) });
      writeSse(res, { done: true });
      return res.end();
    }

    let sentAny = false;
    const lines = rawText.split(/\r?\n/);

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();
      if (!trimmed.startsWith("data:")) continue;
      const payloadStr = trimmed.slice(5).trim();
      if (!payloadStr || payloadStr === "[DONE]") continue;
      try {
        const parsed = JSON.parse(payloadStr);
        const piece = extractText(parsed);
        if (piece) {
          sentAny = true;
          writeSse(res, { content: piece });
        }
      } catch (err) {
        if (err.message && !err.message.includes("JSON")) {
          writeSse(res, { error: err.message });
          writeSse(res, { done: true });
          return res.end();
        }
      }
    }

    if (!sentAny && rawText.trim()) {
      try {
        const singleObj = JSON.parse(rawText);
        const fallbackPiece = extractText(singleObj);
        if (fallbackPiece) {
          sentAny = true;
          writeSse(res, { content: fallbackPiece });
        }
      } catch (_) {}
    }

    if (!sentAny) {
      writeSse(res, { error: "Groq se koi text nahi mila." });
    }

    writeSse(res, { done: true });
    res.end();
  } catch (err) {
    if (err.name !== "AbortError") {
      writeSse(res, { error: err.message || "Stream error" });
    }
    res.end();
  }
});

app.post("/api/image", upload.single("image"), async (req, res) => {
  const hfToken = process.env.HF_TOKEN;
  if (!hfToken) {
    return res.status(400).json({ error: "HF_TOKEN is not configured on the server." });
  }

  const prompt = String(req.body?.prompt || "Enhance photo cleanly").trim();
  const model = process.env.HF_IMAGE_MODEL || "black-forest-labs/FLUX.1-schnell";

  try {
    const hfRes = await fetch(`https://router.huggingface.co/hf-inference/models/${model}`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${hfToken}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ inputs: prompt })
    });

    if (!hfRes.ok) {
      const errTxt = await hfRes.text().catch(() => "Hugging Face error");
      return res.status(hfRes.status).json({ error: errTxt.slice(0, 250) });
    }

    const arrayBuf = await hfRes.arrayBuffer();
    const contentType = hfRes.headers.get("content-type") || "image/png";
    const base64Img = `data:${contentType};base64,${Buffer.from(arrayBuf).toString("base64")}`;
    return res.json({ image: base64Img });
  } catch (err) {
    return res.status(500).json({ error: err.message || "Image generation failed" });
  }
});

app.post("/api/video", (req, res) => {
  return res.status(501).json({
    error: "Video editing service is not configured on the server yet."
  });
});

app.get("*", (req, res) => {
  res.sendFile(path.join(__dirname, "public", "index.html"));
});

app.listen(PORT, () => {
  console.log(`RAM GPT server running on port ${PORT}`);
});
