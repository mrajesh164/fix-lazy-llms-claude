"""Shared utilities for the Fixing Lazy LLMs experiments."""

import json
import os
import re
import time
import random
import hashlib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
from openai import OpenAI

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

def _build_client() -> OpenAI:
    """Build an OpenAI-compatible client for OpenAI or OpenRouter.

    Priority:
    1) OPENAI_BASE_URL -> any OpenAI-compatible endpoint (e.g., Modal + vLLM)
    2) OPENROUTER_API_KEY -> OpenRouter endpoint
    3) OPENAI_API_KEY -> OpenAI endpoint
    """
    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    custom_base_url = os.environ.get("OPENAI_BASE_URL")
    openai_key = os.environ.get("OPENAI_API_KEY")

    if custom_base_url:
        # Many self-hosted OpenAI-compatible servers don't require auth;
        # the SDK still expects a non-empty key string.
        key = openai_key or os.environ.get("LOCAL_OPENAI_API_KEY") or "dummy-key"
        return OpenAI(api_key=key, base_url=custom_base_url.rstrip("/"))

    if openrouter_key:
        base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        headers = {}
        if os.environ.get("OPENROUTER_HTTP_REFERER"):
            headers["HTTP-Referer"] = os.environ["OPENROUTER_HTTP_REFERER"]
        if os.environ.get("OPENROUTER_X_TITLE"):
            headers["X-Title"] = os.environ["OPENROUTER_X_TITLE"]
        return OpenAI(api_key=openrouter_key, base_url=base_url, default_headers=headers or None)

    if openai_key:
        return OpenAI(api_key=openai_key)

    raise RuntimeError(
        "Missing API configuration. Set one of: OPENROUTER_API_KEY, OPENAI_BASE_URL (optionally OPENAI_API_KEY), or OPENAI_API_KEY."
    )


def _using_openrouter() -> bool:
    # If OPENAI_BASE_URL is set, force OpenAI-compatible path (e.g., Modal) even if
    # an OpenRouter key is present in the shell.
    return bool(os.environ.get("OPENROUTER_API_KEY")) and not bool(os.environ.get("OPENAI_BASE_URL"))


def _call_openrouter_chat(
    messages: list,
    model: str,
    temperature: float,
    max_tokens: int,
    logprobs: bool = False,
    stop: Optional[list[str] | str] = None,
) -> dict:
    """Call OpenRouter chat completions directly via HTTP for robust payload parsing."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")

    base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    url = f"{base_url}/chat/completions"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if logprobs:
        payload["logprobs"] = True
    if stop is not None:
        payload["stop"] = stop

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if os.environ.get("OPENROUTER_HTTP_REFERER"):
        headers["HTTP-Referer"] = os.environ["OPENROUTER_HTTP_REFERER"]
    if os.environ.get("OPENROUTER_X_TITLE"):
        headers["X-Title"] = os.environ["OPENROUTER_X_TITLE"]

    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"OpenRouter network error: {e}") from e

    data = json.loads(raw)
    if data.get("error"):
        raise RuntimeError(f"OpenRouter error payload: {data['error']}")

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter returned no choices. Raw keys: {list(data.keys())}")

    msg = choices[0].get("message", {})
    finish_reason = choices[0].get("finish_reason")
    content = msg.get("content", "")
    if isinstance(content, list):
        text_parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        content = "\n".join([t for t in text_parts if t])
    if content is None:
        content = ""

    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens) or 0)
    lp = ((choices[0].get("logprobs") or {}).get("content")) if isinstance(choices[0], dict) else None
    token_logprobs = _normalize_token_logprobs(lp)

    return {
        "content": content,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
        "token_logprobs": token_logprobs,
    }


# API setup (lazy to allow non-API scripts to import utils without keys set)
client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global client
    if client is None:
        client = _build_client()
    return client

# Cache for API responses to avoid redundant calls
CACHE_DIR = PROJECT_ROOT / "results" / ".cache"
CACHE_DIR.mkdir(exist_ok=True)


def get_cache_key(
    model: str,
    messages: list,
    temperature: float,
    max_tokens: int,
    logprobs: bool,
    stop: Optional[list[str] | str] = None,
) -> str:
    """Generate a deterministic cache key for an API call."""
    content = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "logprobs": logprobs,
            "stop": stop,
        },
        sort_keys=True,
    )
    return hashlib.sha256(content.encode()).hexdigest()


def call_llm(
    messages: list,
    model: str = "deepseek/deepseek-r1-0528:free",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    logprobs: bool = False,
    stop: Optional[list[str] | str] = None,
    use_cache: bool = True,
) -> dict:
    """Call the OpenAI API with caching and retry logic.

    Returns dict with:
    - content
    - finish_reason
    - truncated (finish_reason == "length")
    - usage (prompt_tokens, completion_tokens, total_tokens)
    - token_logprobs (if available)
    """
    cache_key = get_cache_key(model, messages, temperature, max_tokens, logprobs, stop=stop)
    cache_file = CACHE_DIR / f"{cache_key}.json"

    if use_cache and cache_file.exists():
        return json.loads(cache_file.read_text())

    api_client = _get_client()
    current_logprobs = logprobs
    current_max_tokens = max_tokens

    for attempt in range(5):
        try:
            if _using_openrouter():
                result = _call_openrouter_chat(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=current_max_tokens,
                    logprobs=current_logprobs,
                    stop=stop,
                )
                if use_cache:
                    cache_file.write_text(json.dumps(result))
                return result

            request_kwargs = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": current_max_tokens,
            }
            if current_logprobs:
                request_kwargs["logprobs"] = True
            if stop is not None:
                request_kwargs["stop"] = stop

            response = api_client.chat.completions.create(**request_kwargs)

            # Some OpenRouter models may omit fields (e.g., usage/content) in edge cases.
            choices = getattr(response, "choices", None)
            if not choices:
                raise RuntimeError(f"API response contained no choices for model={model}")

            message = choices[0].message
            finish_reason = getattr(choices[0], "finish_reason", None)
            content = getattr(message, "content", None)
            if isinstance(content, list):
                # Newer schema may return content parts.
                text_parts = []
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text" and part.get("text"):
                            text_parts.append(part["text"])
                    elif hasattr(part, "type") and getattr(part, "type") == "text" and getattr(part, "text", None):
                        text_parts.append(part.text)
                content = "\n".join(text_parts)
            if content is None:
                content = ""

            usage_obj = getattr(response, "usage", None)
            prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
            total_tokens = int(getattr(usage_obj, "total_tokens", prompt_tokens + completion_tokens) or 0)
            choice_logprobs = getattr(choices[0], "logprobs", None)
            token_logprobs = _normalize_token_logprobs(getattr(choice_logprobs, "content", None))

            result = {
                "content": content,
                "finish_reason": finish_reason,
                "truncated": finish_reason == "length",
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                },
                "token_logprobs": token_logprobs,
            }
            if use_cache:
                cache_file.write_text(json.dumps(result))
            return result
        except Exception as e:
            err_msg = str(e).lower()
            if current_logprobs and ("logprob" in err_msg or "unsupported_parameter" in err_msg):
                print("  logprobs not supported by this backend/model; continuing without logprobs.")
                current_logprobs = False
                continue

            # Handle context-window errors by shrinking max_tokens dynamically.
            # Example provider message:
            # "You passed 4097 input tokens ... context length is only 8192 tokens ..."
            input_match = re.search(r"passed\s+(\d+)\s+input\s+tokens", err_msg)
            ctx_match = re.search(r"context\s+length\s+is\s+only\s+(\d+)\s+tokens", err_msg)
            if (
                ("context length" in err_msg or "maximum input length" in err_msg)
                and input_match
                and ctx_match
            ):
                input_tokens = int(input_match.group(1))
                ctx_tokens = int(ctx_match.group(1))
                # Keep a small safety buffer to avoid off-by-one rejections.
                new_max = max(16, ctx_tokens - input_tokens - 16)
                if new_max < current_max_tokens:
                    print(
                        f"  Reducing max_tokens from {current_max_tokens} to {new_max} due to context limit."
                    )
                    current_max_tokens = new_max
                    continue

            wait = 2 ** attempt
            print(f"  API error (attempt {attempt+1}, {type(e).__name__}): {e}. Retrying in {wait}s...")
            time.sleep(wait)

    raise RuntimeError(f"Failed after 5 attempts for model={model}")


def load_gsm8k(split: str = "test", n: Optional[int] = None) -> list[dict]:
    """Load GSM8K dataset. Returns list of {question, answer, numerical_answer}."""
    path = DATASETS_DIR / "gsm8k" / f"{split}.jsonl"
    data = []
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            # Extract the numerical answer after ####
            num_answer = item["answer"].split("####")[-1].strip()
            # Remove commas from numbers like 70,000
            num_answer = num_answer.replace(",", "")
            data.append({
                "question": item["question"],
                "full_answer": item["answer"],
                "numerical_answer": num_answer,
            })
    if n is not None:
        random.seed(SEED)
        data = random.sample(data, min(n, len(data)))
    return data


def load_aime2025(split: str = "test", n: Optional[int] = None) -> list[dict]:
    """Load AIME 2025 dataset from JSONL.

    Expected schema per line:
      {"question": "...", "answer": "..."}
    """
    path = DATASETS_DIR / "aime2025" / f"{split}.jsonl"
    data = []
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            answer = str(item["answer"]).strip().replace(",", "")
            data.append({
                "question": item["question"],
                "full_answer": item["answer"],
                "numerical_answer": answer,
            })

    if n is not None:
        random.seed(SEED)
        data = random.sample(data, min(n, len(data)))
    return data


def load_problems(dataset: str = "gsm8k", split: str = "test", n: Optional[int] = None) -> list[dict]:
    """Load supported benchmark datasets with a common schema."""
    dataset = dataset.lower()
    if dataset == "gsm8k":
        return load_gsm8k(split=split, n=n)
    if dataset == "aime2025":
        return load_aime2025(split=split, n=n)
    raise ValueError(f"Unsupported dataset '{dataset}'. Use one of: gsm8k, aime2025")


def extract_numerical_answer(response: str) -> Optional[str]:
    """Extract the final numerical answer from an LLM response.

    Looks for patterns like "#### 42", "the answer is 42", "= 42", etc.
    Returns the number as a string, or None if not found.
    """
    # Try #### pattern first (most explicit)
    match = re.search(r"####\s*([\-\d,\.]+)", response)
    if match:
        return match.group(1).replace(",", "").strip()

    # Try "the answer is X" pattern
    match = re.search(r"(?:the\s+)?(?:final\s+)?answer\s+is[:\s]*\$?([\-\d,\.]+)", response, re.IGNORECASE)
    if match:
        return match.group(1).replace(",", "").strip()

    # Try "= $X" or "= X" at end of lines
    matches = re.findall(r"=\s*\$?([\-\d,\.]+)\s*$", response, re.MULTILINE)
    if matches:
        return matches[-1].replace(",", "").strip()

    # Try boxed answer (LaTeX style)
    match = re.search(r"\\boxed\{([\-\d,\.]+)\}", response)
    if match:
        return match.group(1).replace(",", "").strip()

    # Last resort: find the last number in the response
    matches = re.findall(r"\b([\-]?\d[\d,]*\.?\d*)\b", response)
    if matches:
        return matches[-1].replace(",", "").strip()

    return None


def check_answer(predicted: Optional[str], gold: str) -> bool:
    """Check if predicted answer matches gold answer numerically."""
    if predicted is None:
        return False
    try:
        pred_val = float(predicted.replace(",", ""))
        gold_val = float(gold.replace(",", ""))
        return abs(pred_val - gold_val) < 1e-6
    except ValueError:
        return predicted.strip() == gold.strip()


def count_tokens_approx(text: str) -> int:
    """Approximate token count (words * 1.3)."""
    return int(len(text.split()) * 1.3)


def model_to_slug(model: str) -> str:
    """Convert model id into a filesystem-safe slug for result filenames."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def default_max_tokens(model: str, dataset: str) -> int:
    """Choose a default completion budget by dataset/backend.

    For AIME on local/self-hosted models (e.g., Modal via OPENAI_BASE_URL),
    allow longer outputs because solutions are often longer.
    """
    dataset = (dataset or "").lower()
    model_l = (model or "").lower()
    is_local_openai_compatible = bool(os.environ.get("OPENAI_BASE_URL"))

    # Qwen3-32B on our Modal config uses max_model_len=12288. For AIME we keep at
    # least a 2048 completion budget per project requirements.
    if dataset == "aime2025" and is_local_openai_compatible and "qwen3-32b" in model_l:
        return 2048

    if dataset == "aime2025" and is_local_openai_compatible:
        return 3072
    return 2048


def final_answer_instruction(dataset: str) -> str:
    """Return the required final answer format by dataset."""
    if (dataset or "").lower() == "aime2025":
        return r"End with exactly: Final answer: \boxed{<integer>}."
    return "End with your final numerical answer on a line like: #### [number]."


def _normalize_token_logprobs(raw) -> Optional[list[dict]]:
    """Normalize provider logprobs payload into [{'token': str, 'logprob': float}]."""
    if raw is None:
        return None
    out = []
    for item in raw:
        if isinstance(item, dict):
            token = item.get("token", "")
            lp = item.get("logprob", None)
        else:
            token = getattr(item, "token", "")
            lp = getattr(item, "logprob", None)
        if lp is None:
            continue
        try:
            lp_val = float(lp)
        except (TypeError, ValueError):
            continue
        out.append({"token": str(token), "logprob": lp_val})
    return out or None


def _token_spans(tokens: list[dict]) -> list[tuple[int, int]]:
    spans = []
    cursor = 0
    for t in tokens:
        tok = t.get("token", "")
        start = cursor
        cursor += len(tok)
        spans.append((start, cursor))
    return spans


def _answer_span_logprobs(tokens: list[dict], extracted_answer: Optional[str]) -> tuple[list[float], str]:
    """Return logprobs for final-answer tokens if identifiable."""
    text = "".join(t.get("token", "") for t in tokens)
    spans = _token_spans(tokens)

    # Preferred: tokens on the line after the last #### marker.
    marker_idx = text.rfind("####")
    if marker_idx != -1:
        line_end = text.find("\n", marker_idx)
        if line_end == -1:
            line_end = len(text)
        start = marker_idx + 4
        while start < line_end and text[start] in " \t:":
            start += 1
        lps = []
        for i, (s, e) in enumerate(spans):
            if e <= start or s >= line_end:
                continue
            tok = tokens[i].get("token", "")
            if re.search(r"[\d]", tok):
                lp = tokens[i].get("logprob")
                if np.isfinite(lp):
                    lps.append(float(lp))
        if lps:
            return lps, "after_hash"

    # Fallback: numeric-like tokens in the trailing suffix.
    tail = tokens[-20:]
    lps = []
    for t in tail:
        tok = t.get("token", "")
        lp = t.get("logprob")
        if re.search(r"[\d]", tok) and np.isfinite(lp):
            lps.append(float(lp))
    if lps:
        return lps, "suffix_numeric"

    return [], "none"


def compute_confidence_from_logprobs(
    token_logprobs: Optional[list[dict]],
    response_text: Optional[str] = None,
    extracted_answer: Optional[str] = None,
) -> dict:
    """Compute confidence summaries from token logprobs.

    Returns:
    - overall token confidence
    - numeric-token confidence
    - answer-focused confidence (preferred), estimated from final-answer token span
    """
    if not token_logprobs:
        return {"has_logprobs": False}

    lps = [t["logprob"] for t in token_logprobs if isinstance(t, dict) and np.isfinite(t.get("logprob", np.nan))]
    if not lps:
        return {"has_logprobs": False}

    numeric_lps = [
        t["logprob"]
        for t in token_logprobs
        if isinstance(t, dict)
        and np.isfinite(t.get("logprob", np.nan))
        and re.search(r"[\d]", t.get("token", ""))
    ]

    avg_lp = float(np.mean(lps))
    out = {
        "has_logprobs": True,
        "avg_token_logprob": avg_lp,
        "avg_token_prob": float(np.exp(avg_lp)),
    }
    if numeric_lps:
        avg_num_lp = float(np.mean(numeric_lps))
        out["avg_numeric_token_logprob"] = avg_num_lp
        out["avg_numeric_token_prob"] = float(np.exp(avg_num_lp))
    else:
        out["avg_numeric_token_logprob"] = None
        out["avg_numeric_token_prob"] = None

    answer_lps, method = _answer_span_logprobs(token_logprobs, extracted_answer)
    out["answer_conf_method"] = method
    out["answer_token_count"] = len(answer_lps)
    if answer_lps:
        avg_ans_lp = float(np.mean(answer_lps))
        out["answer_token_logprob"] = avg_ans_lp
        out["answer_token_prob"] = float(np.exp(avg_ans_lp))
    else:
        out["answer_token_logprob"] = None
        out["answer_token_prob"] = None
    return out


def retry_if_truncated_no_answer(
    *,
    messages: list,
    model: str,
    temperature: float,
    max_tokens: int,
    result: dict,
    extracted_answer: Optional[str],
    stop: Optional[list[str] | str] = None,
    retry_cap: int = 3072,
) -> tuple[dict, bool]:
    """Retry once with larger max_tokens iff output was truncated and no answer was extracted."""
    if not result.get("truncated", False):
        return result, False
    if extracted_answer is not None:
        return result, False

    # Bump conservatively to avoid hitting context-window limits on second-pass prompts.
    retry_tokens = min(max_tokens + min(512, max_tokens), retry_cap)
    if retry_tokens <= max_tokens:
        return result, False

    retry_result = call_llm(
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=retry_tokens,
        logprobs=True,
        stop=stop,
    )
    return retry_result, True


def load_resume_results(output_path: Path, keys: list[str], n_items: int) -> dict[str, list]:
    """Load prior results and shape them for resume-by-index execution.

    For each key, returns a list with length n_items containing either:
    - existing dict result (success or error), or
    - None if missing/uninitialized
    """
    slots = {k: [None] * n_items for k in keys}
    if not output_path.exists():
        return slots

    try:
        raw = json.loads(output_path.read_text())
    except Exception:
        return slots

    if not isinstance(raw, dict):
        return slots

    for key in keys:
        existing = raw.get(key, [])
        if not isinstance(existing, list):
            continue
        for i, item in enumerate(existing[:n_items]):
            slots[key][i] = item
    return slots
