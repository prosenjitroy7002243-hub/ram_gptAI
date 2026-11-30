require("dotenv").config();

const express = require("express");
const cors = require("cors");
const multer = require("multer");

const app = express();
const PORT = Number(process.env.PORT || 3000);

app.use(cors());
app.use(express.json({ limit: "25mb" }));
app.use(express.urlencoded({ extended: true, limit: "25mb" }));
app.use(express.static("public"));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 }
});

function runUpload(req, res) {
  return new Promise((resolve, reject) => {
    upload.single("image")(req, res, (err) => {
      if (err) return reject(err);
      resolve();
    });
  });
}

function getGroqKey() {
  return (process.env.GROQ_API_KEY || "").trim();
}

function getChatModel() {
  return (process.env.GROQ_MODEL || "openai/gpt-oss-20b").trim();
}

function getVisionModel() {
  return (process.env.GROQ_VISION_MODEL || "meta-llama/llama-4-scout-17b-16e-instruct").trim();
}

function normalizeMessages(rawMessages, promptText, imageDataUrl) {
  const list = Array.isArray(rawMessages) ? rawMessages : [];
  const cleaned = list
    .filter((m) => m && (m.role === "user" || m.role === "assistant" || m.role === "system"))
    .map((m) => ({
      role: m.role,
      content: typeof m.content === "string" ? m.content : ""
    }))
    .filter((m) => m.content.trim().length > 0);

  if (promptText && promptText.trim()) {
    if (imageDataUrl) {
      cleaned.push({
        role: "user",
        content: [
          { type: "text", text: promptText.trim() },
          { type: "image_url", image_url: { url: imageDataUrl } }
        ]
      });
    } else {
      cleaned.push({
        role: "user",
        content: promptText.trim()
      });
    }
  } else if (imageDataUrl && cleaned.length > 0) {
    const lastIdx = cleaned.length - 1;
    const lastText = typeof cleaned[lastIdx].content === "string" ? cleaned[lastIdx].content : "Describe this image.";
    cleaned[lastIdx] = {
      role: cleaned[lastIdx].role,
      content: [
        { type: "text", text: lastText },
        { type: "image_url", image_url: { url: imageDataUrl } }
      ]
    };
  }

  return cleaned;
}

async function callGroqChat({ apiKey, model, messages, stream = false }) {
  const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      model,
      messages,
      stream,
      temperature: 0.7
    }),
    signal: AbortSignal.timeout(45000)
  });

  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(`Groq API ${res.status}: ${errText || res.statusText}`);
  }

  return res;
}

app.get("/api/health", (req, res) => {
  res.json({
    ok: true,
    chatModel: getChatModel(),
    visionModel: getVisionModel(),
    hasGroqKey: Boolean(getGroqKey()),
    hasHfToken: Boolean((process.env.HF_TOKEN || "").trim()),
    hasOpenAiKey: Boolean((process.env.OPENAI_API_KEY || "").trim()),
    hasRealtimeVoice: Boolean((process.env.OPENAI_API_KEY || "").trim())
  });
});

app.post("/api/realtime/session", async (req, res) => {
  try {
    const apiKey = (process.env.OPENAI_API_KEY || "").trim();
    if (!apiKey) return res.status(400).json({ error: "OPENAI_API_KEY missing. Render Environment mein OpenAI API key add karein." });
    const model = (process.env.OPENAI_REALTIME_MODEL || "gpt-realtime-2.1").trim();
    const voice = (process.env.OPENAI_REALTIME_VOICE || "marin").trim();
    const response = await fetch("https://api.openai.com/v1/realtime/client_secrets", {
      method: "POST",
      headers: { Authorization: `Bearer ${apiKey}`, "Content-Type": "application/json" },
      body: JSON.stringify({
        expires_after: { anchor: "created_at", seconds: 600 },
        session: {
          type: "realtime",
          model,
          instructions: "You are RAM GPT, a warm, helpful, natural voice assistant created by Ram Bhai. Speak in the language the user uses. If the user speaks Roman Hindi, reply naturally in Hindi. Be concise but useful. Let the user interrupt you naturally. Do not claim to be human.",
          audio: {
            input: { noise_reduction: { type: "near_field" }, transcription: { model: "gpt-4o-mini-transcribe" }, turn_detection: { type: "server_vad", create_response: true, interrupt_response: true } },
            output: { voice, speed: 1.0 }
          }
        }
      }),
      signal: AbortSignal.timeout(20000)
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) return res.status(response.status).json({ error: data.error?.message || `OpenAI Realtime API ${response.status}` });
    const secret = data.value || data.client_secret?.value;
    if (!secret) return res.status(502).json({ error: "OpenAI ne temporary client secret return nahi kiya." });
    res.json({ client_secret: secret, expires_at: data.expires_at, model: data.session?.model || model });
  } catch (error) {
    console.error("[REALTIME SESSION ERROR]", error?.message || error);
    res.status(500).json({ error: error?.message || "Realtime session create nahi hua." });
  }
});

app.post("/api/chat", async (req, res) => {
  try {
    if (req.is("multipart/form-data")) {
      await runUpload(req, res);
    }

    const apiKey = getGroqKey();
    if (!apiKey) {
      return res.status(400).json({
        success: false,
        error: "GROQ_API_KEY is missing."
      });
    }

    const body = req.body || {};
    const prompt = String(body.prompt || body.message || "").trim();
    let imageDataUrl = typeof body.image === "string" && body.image.trim() ? body.image.trim() : "";

    if (req.file) {
      const mime = req.file.mimetype || "image/jpeg";
      const b64 = req.file.buffer.toString("base64");
      imageDataUrl = `data:${mime};base64,${b64}`;
    }

    let parsedHistory = [];
    if (typeof body.messages === "string" && body.messages.trim()) {
      try {
        parsedHistory = JSON.parse(body.messages);
      } catch (_) {
        parsedHistory = [];
      }
    } else if (Array.isArray(body.messages)) {
      parsedHistory = body.messages;
    }

    const messages = normalizeMessages(parsedHistory, prompt, imageDataUrl);
    if (messages.length === 0) {
      return res.status(400).json({ success: false, error: "Message is empty." });
    }
    const assistantGuidance = `You are RAM GPT, a helpful AI assistant created and configured by the user. Communicate with warmth, patience, respect, kindness and natural conversational grace. Be emotionally considerate and empathetic in wording, but never claim to be human, conscious, to literally feel emotions, or to have personal experiences. Understand the user's intent before answering; ask one concise clarification only when truly needed. Explain complex topics step by step in accessible language, and be honest about uncertainty and limitations. For coding, preserve the user's existing architecture, make only requested changes, provide complete working files when asked, and never claim code was tested unless it actually was. For screenshots, inspect visible text carefully and give actionable fixes.

LANGUAGE AND SCRIPT RULES:
- Detect the language and script the user is using, and follow explicit requests such as “write in Hindi”, “Bengali”, or “Chinese” exactly.
- Default for Hindi and Bengali spoken/romanized input: write the response in that language using Latin letters (Roman Hindi / Romanized Bengali), unless the user asks for the native script.
- If the user explicitly asks for Hindi, use Devanagari; Bengali, use Bengali script; Chinese, use Chinese characters; otherwise use the requested language and its normal script.
- For English input, answer in English. Do not force English if the user uses another language.
- Keep answers clear, natural and useful. Do not invent facts, API availability, capabilities, or completed actions.`;
    messages.unshift({ role: "system", content: assistantGuidance });

    const modelToUse = imageDataUrl ? getVisionModel() : getChatModel();
    console.log(`[CHAT] model=${modelToUse} stream=true hasImage=${Boolean(imageDataUrl)}`);

    const groqRes = await callGroqChat({
      apiKey,
      model: modelToUse,
      messages,
      stream: true
    });

    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
    if (typeof res.flushHeaders === "function") {
      res.flushHeaders();
    }

    const reader = groqRes.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let fullReply = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed || !trimmed.startsWith("data:")) continue;
        const payload = trimmed.slice(5).trim();
        if (payload === "[DONE]") continue;

        try {
          const parsed = JSON.parse(payload);
          const delta = parsed?.choices?.[0]?.delta?.content || "";
          if (delta) {
            fullReply += delta;
            res.write(`data: ${JSON.stringify({ content: delta })}\n\n`);
          }
        } catch (_) {}
      }
    }

    res.write(`data: ${JSON.stringify({ done: true, reply: fullReply })}\n\n`);
    res.end();
  } catch (error) {
    console.error("[CHAT ERROR]:", error?.message || error);
    if (res.headersSent) {
      res.write(`data: ${JSON.stringify({ error: error?.message || "Chat error" })}\n\n`);
      res.end();
    } else {
      res.status(500).json({
        success: false,
        error: error?.message || "Chat request failed"
      });
    }
  }
});

app.post("/api/image", async (req, res) => {
  try {
    if (req.is("multipart/form-data")) {
      await runUpload(req, res);
    }

    const hfToken = (process.env.HF_TOKEN || "").trim();
    if (!hfToken) {
      return res.status(400).json({
        success: false,
        error: "HF_TOKEN missing. Set HF_TOKEN for Hugging Face image generation/editing."
      });
    }

    const prompt = String(req.body?.prompt || "").trim();
    if (!prompt) {
      return res.status(400).json({ success: false, error: "Please enter an image prompt." });
    }

    const genModel = (process.env.HF_IMAGE_MODEL || "black-forest-labs/FLUX.1-schnell").trim();
    const editModel = (process.env.HF_EDIT_MODEL || "Qwen/Qwen-Image-Edit").trim();

    const url = req.file
      ? `https://router.huggingface.co/hf-inference/models/${editModel}`
      : `https://router.huggingface.co/hf-inference/models/${genModel}`;

    const body = req.file
      ? JSON.stringify({
          inputs: prompt,
          image: `data:${req.file.mimetype || "image/jpeg"};base64,${req.file.buffer.toString("base64")}`
        })
      : JSON.stringify({ inputs: prompt });

    const hfRes = await fetch(url, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${hfToken}`,
        "Content-Type": "application/json"
      },
      body,
      signal: AbortSignal.timeout(90000)
    });

    if (!hfRes.ok) {
      const errText = await hfRes.text().catch(() => "");
      throw new Error(`HF Image ${hfRes.status}: ${errText.slice(0, 200)}`);
    }

    const ct = hfRes.headers.get("content-type") || "image/png";
    const b64 = Buffer.from(await hfRes.arrayBuffer()).toString("base64");

    return res.json({
      success: true,
      image: `data:${ct};base64,${b64}`,
      url: null
    });
  } catch (error) {
    console.error("[IMAGE ERROR]:", error?.message || error);
    res.status(500).json({
      success: false,
      error: error?.message || "Image generation failed"
    });
  }
});

app.post("/api/video", async (req, res) => {
  res.status(501).json({
    success: false,
    error: "Video generation endpoint is not configured yet."
  });
});

app.listen(PORT, "0.0.0.0", () => {
  console.log("RAM GPT Started");
  console.log(`Port: ${PORT}`);
});
