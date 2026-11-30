# RAM GPT

A simple RAM GPT web-app starter with:
- Mobile-friendly chat interface
- Node.js + Express backend
- Gemini API connection (server-side; API key is not exposed in browser code)
- Optional image attachment for image questions

## Requirements
- Node.js 20 or newer
- A Gemini API key from Google AI Studio

## Setup
1. Extract the `ram-gpt` folder.
2. Open a terminal inside the `ram-gpt` folder.
3. Install packages:
   ```bash
   npm install
   ```
4. Copy `.env.example` to a new file named `.env`.
5. Open `.env` and paste your NEW Gemini API key after `GEMINI_API_KEY=`.
6. Start the app:
   ```bash
   npm start
   ```
7. Open `http://localhost:3000` in your browser.

## Important
- Never paste your API key into `public/index.html`, screenshots, GitHub, or public chats.
- Keep `.env` private. It is excluded by `.gitignore`.
- If a real API key was shared publicly or in a chat, revoke/rotate it in Google AI Studio and use a new key.
- This is a starter text + image chat app. Video generation, audio generation, file tools, user accounts, and deployment are not included yet.
- Gemini API usage may incur charges or have rate limits depending on your Google account and API plan.
