"""
query/llm.py  —  the ONE shared LLM client (Groq, OpenAI-compatible).

Why a shared client: every module used to build its own with the library defaults — a 600-second
read timeout. With only a few server threads, one stuck Groq call could hold a thread for up to
~30 minutes (600s x 3 attempts). Here we set a sane limit once, for everyone.

LLM_TIMEOUT (seconds, default 30) can be tuned with an environment variable.

CHEAP: extra arguments for the small, easy steps (route, rewrite, follow-up rewrite, fact-check, small talk,
repo extraction). gpt-oss models "think" before answering and Groq counts those hidden reasoning tokens
against the per-minute cap. Measured on the same questions (low vs the default "medium"):
  - routing accuracy 18/18 both  - fact-check caught the fabricated claim 8/8 both
  - rewrite tokens 4,674 vs 10,289 (-55%), retrieval quality NOT worse (full: recall@10 100%, MRR 0.944 vs 0.843)
So the easy steps think "low". The final ANSWER (strong model) keeps the default.
Set CHEAP_REASONING=medium to roll back with no code change.
"""
import os

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(".env.local")

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
    timeout=float(os.environ.get("LLM_TIMEOUT", "30")),   # give up on a stuck call after 30s
    # Keep 2 retries: Groq's free tier rate-limits by tokens/minute and asks for a SHORT wait
    # (tested: "try again in ~0.3s"). With 1 retry those requests failed in testing; the retries
    # wait for the server's suggested delay, and the 30s timeout still bounds a stuck call
    # (worst case 3 x 30s = 90s, under gunicorn's 180s).
    max_retries=2,
)

CHEAP = {"reasoning_effort": os.environ.get("CHEAP_REASONING", "low")}   # use as: create(..., **CHEAP)
