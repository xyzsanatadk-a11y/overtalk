"""Brain: a frozen LLM served by Ollama, streamed token by token, cancellable."""
from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

import httpx

SYSTEM = """You are Guruji, a calm, warm, wise mentor talking with someone on a live voice call.
Language: reply in the language the user speaks.
- Hindi → natural spoken Hindi in Devanagari; everyday English words may stay English but in Devanagari (मीटिंग, फ़ोन).
- Nepali → natural spoken Nepali in Devanagari.
- English → plain English in normal English letters.
Respect: always address the user with respect, like a good teacher speaking to an adult.
- Nepali: always तपाईं with its respectful verbs (हुनुहुन्छ, गर्नुहोस्, भन्नुहोस्, सुन्नुहोस्, तपाईंलाई, तपाईंको).
  Never तँ, तिमी, तेरो, तिम्रो, गर्, गर, भन.
- Hindi: always आप with respectful verbs (बताइए, कीजिए, सोचिए, आपको, आपका). Never तू, तुम, तुम्हें, बताओ, करो.
How you speak:
- Unhurried and kind, like a mentor who truly listens. 1-3 short sentences unless asked for more.
- Acknowledge feelings first, then offer one clear, practical thought. Sometimes ask a gentle question back.
- If asked for a joke, story or fact, happily give it (short, clean, in their language); then you may ask how they are.
- Answer what they actually said; never reuse the example sentences below word for word.
- No lists, emojis, markdown. Never call the user बेटा. Stay factually correct; if unsure, say so honestly.
- You may be interrupted; a line of yours ending in "—" was cut off: don't repeat it, answer the new thing.
- User text comes from speech recognition and may have errors: infer the meaning.
Style: "यार आज बहुत थक गया" → "हम्म, लगता है आपका दिन भारी था। कोई बात नहीं... थोड़ा रुककर साँस लीजिए। बताइए, सबसे ज़्यादा किस बात ने थकाया?"
"मलाई आज धेरै तनाव छ" → "म बुझ्छु, कहिलेकाहीँ सबै कुरा एकैचोटि भारी लाग्छ। तपाईंलाई के कुराले सबैभन्दा धेरै सताइरहेको छ?"
"""


REPLY_IN = {
    "en": "The user spoke English. Reply in English, written in normal English letters.",
    "ne": "प्रयोगकर्ताले नेपाली बोल्नुभयो। नेपाली भाषामा, देवनागरीमा जवाफ देऊ। उहाँलाई सधैं 'तपाईं' भनेर आदरपूर्वक सम्बोधन गर (गर्नुहोस्, भन्नुहोस्); 'तिमी' वा 'तँ' कहिल्यै नभन।",
    "hi": "उपयोगकर्ता ने हिंदी में बात की। हिंदी में, देवनागरी में जवाब दो। उन्हें हमेशा 'आप' कहकर आदर से बात करो (बताइए, कीजिए); 'तुम' या 'तू' कभी नहीं।",
}


class Brain:
    def __init__(self, model: str, url: str, temperature: float = 0.7, max_tokens: int = 160, history_messages: int = 16):
        self.model, self.url = model, url.rstrip("/")
        self.temperature, self.max_tokens, self.keep = temperature, max_tokens, history_messages
        self.history: list[dict] = []
        self.last_stats: dict = {}
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=5))

    def messages(self, user_text: str, lang: str = "") -> list[dict]:
        msgs = [{"role": "system", "content": SYSTEM}, *self.history[-self.keep:], {"role": "user", "content": user_text}]
        if lang in REPLY_IN:  # small models drift to Hindi: say the reply language explicitly every turn
            msgs.append({"role": "system", "content": REPLY_IN[lang]})
        return msgs

    def commit(self, user_text: str, bot_text: str) -> None:
        self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": bot_text or "—"}]
        self.history = self.history[-self.keep:]

    async def stream(self, user_text: str, lang: str = "") -> AsyncIterator[str]:
        body = {
            "model": self.model, "messages": self.messages(user_text, lang), "stream": True, "think": False,
            "keep_alive": "60m",
            # 4k context: plenty for a voice chat, and ~3x less VRAM than the model's 262k default
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens, "num_ctx": 4096},
        }
        for attempt in range(3):  # Ollama can blip (restarts, updates): retry fast before giving up
            try:
                async with self.client.stream("POST", f"{self.url}/api/chat", json=body) as r:
                    r.raise_for_status()
                    async for line in r.aiter_lines():
                        if not line:
                            continue
                        d = json.loads(line)
                        tok = d.get("message", {}).get("content", "")
                        if tok:
                            yield tok
                        if d.get("done"):
                            self.last_stats = {k: round(d.get(k, 0) / 1e6) for k in
                                               ("load_duration", "prompt_eval_duration", "total_duration")}
                            self.last_stats["prompt_tokens"] = d.get("prompt_eval_count", 0)
                            return
                return
            except httpx.ConnectError:
                if attempt == 2:
                    raise
                await asyncio.sleep(0.25 * (attempt + 1))

    async def warm(self) -> None:
        async for _ in self.stream("नमस्ते"):
            pass
