"""大模型调用（OpenAI 兼容接口）：密钥只从环境变量读取。"""
import json
import os
import time

from .. import config as C


def make_client():
    from openai import OpenAI
    key = os.getenv(C.LLM_KEY_ENV)
    if not key:
        raise RuntimeError(f"environment variable {C.LLM_KEY_ENV} is not set")
    return OpenAI(api_key=key, base_url=C.LLM_BASE_URL, timeout=120.0, max_retries=2)


def chat(client, prompt, system=None, model=None, temperature=0.0, retries=4, thinking=False):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    extra = {} if thinking else {"thinking": {"type": "disabled"}}
    last = None
    for attempt in range(retries):
        try:
            t0 = time.perf_counter()
            r = client.chat.completions.create(model=model or C.LLM_MODEL, temperature=temperature, messages=msgs,
                                               extra_body=extra)
            return (r.choices[0].message.content or ""), time.perf_counter() - t0
        except Exception as exc:
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise last


def extract_json(text):
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.startswith("json"):
            t = t[4:]
    starts = [i for i, ch in enumerate(t) if ch == "{"]
    ends = [j for j, ch in enumerate(t) if ch == "}"]
    for s in starts:
        for e in reversed(ends):
            if e <= s:
                break
            try:
                return json.loads(t[s:e + 1])
            except Exception:
                continue
    return {}
