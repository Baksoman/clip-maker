import requests
import json
import re
import logging
from typing import Dict, Any, List
from app.config import Config

logger = logging.getLogger(__name__)

def query_ollama(prompt: str, system: str = None) -> str:
    """Send prompt to Ollama with specified model and context size."""
    url = f"{Config.LLM_BASE_URL.rstrip('/')}/api/generate"
    payload = {
        "model": Config.LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "2m",
        "options": {
            "num_ctx": Config.LLM_NUM_CTX,
            "temperature": 0.2
        }
    }
    if system:
        payload["system"] = system

    try:
        response = requests.post(url, json=payload, timeout=90)
        response.raise_for_status()
        data = response.json()
        return data.get("response", "")
    except Exception as e:
        logger.warning(f"Ollama request failed or Ollama not running ({e}). Falling back to internal heuristics.")
        return ""

def unload_ollama_model():
    """Explicitly tell Ollama to unload model weights from GPU VRAM immediately."""
    try:
        url = f"{Config.LLM_BASE_URL.rstrip('/')}/api/generate"
        requests.post(url, json={"model": Config.LLM_MODEL, "keep_alive": 0}, timeout=5)
        logger.info(f"Requested Ollama to unload '{Config.LLM_MODEL}' from VRAM (keep_alive=0).")
    except Exception as e:
        logger.debug(f"Could not unload Ollama model from VRAM: {e}")


def extract_json(text: str) -> Any:
    """Robustly extract and parse JSON from LLM text output."""
    if not text:
        return None
    # Look for code block ```json ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        text = match.group(1)
    # Find matching braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            pass
    # Try finding array [ ... ]
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            pass
    return None

def find_candidate_highlights(
    transcript_chunk: str,
    start_offset: float = 0.0,
    min_duration: int = 25,
    max_duration: int = 60
) -> List[Dict[str, Any]]:
    """
    Prompt LLM to pick engaging, coherent highlight candidates from transcript text
    within [min_duration, max_duration] seconds, ending on a complete sentence.
    """
    system_prompt = (
        "You are an expert viral video editor specializing in short-form content (TikTok, YouTube Shorts, Reels). "
        "Analyze the transcript and identify up to 3 of the most captivating, self-contained segments. "
        f"Duration of each clip MUST be between {min_duration} and {max_duration} seconds, ending cleanly at a sentence boundary. "
        "Each clip must have an engaging opening hook and end with a clear takeaway. "
        "Respond ONLY with a JSON array."
    )

    prompt = f"""Given this transcript with timestamps (in seconds):
{transcript_chunk}

Output a JSON array of highlights with this exact schema:
[
  {{
    "start_time": <number in seconds>,
    "end_time": <number in seconds>,
    "hook_reason": "<why this will grab attention in first 3 seconds>",
    "summary": "<one sentence summary of the key takeaway>"
  }}
]"""

    response_text = query_ollama(prompt, system=system_prompt)
    parsed = extract_json(response_text)

    if isinstance(parsed, list) and len(parsed) > 0:
        return parsed

    # Heuristic fallback if LLM offline
    logger.info(f"Using heuristic highlight selection ({max_duration}s duration).")
    return [
        {
            "start_time": round(start_offset + 1.0, 2),
            "end_time": round(start_offset + 1.0 + max_duration, 2),
            "hook_reason": "Strong opening statement on innovative technology.",
            "summary": "Key discussion on modern multi-agent systems.",
            "_fallback": True
        }
    ]

def evaluate_clip_with_llm(
    clip_text: str,
    hook_reason: str,
    system_prompt: str = None,
    user_prompt_template: str = None
) -> Dict[str, Any]:
    """
    Critic evaluation via LLM: assesses completeness, standalone context, and hook strength.
    Accepts optional per-user system_prompt and user_prompt_template.
    """
    default_system = (
        "You are a strict viral video quality reviewer. "
        "Assess whether this video segment works as a standalone short clip. "
        "Evaluate on two criteria: 1) Hook strength (1-5), 2) Context completeness (1-5). "
        "Respond ONLY with a JSON object."
    )
    default_template = (
        "Review this transcript of a candidate clip:\n"
        "\"{clip_text}\"\n\n"
        "Proposed hook: {hook_reason}\n\n"
        "Respond with this exact JSON format:\n"
        "{\n"
        "  \"hook_score\": <1-5>,\n"
        "  \"completeness_score\": <1-5>,\n"
        "  \"overall_score\": <1-10>,\n"
        "  \"is_acceptable\": <true or false>,\n"
        "  \"critique\": \"<specific feedback>\",\n"
        "  \"suggestion\": \"<how to adjust start or end boundaries if needed>\"\n"
        "}"
    )

    sys_p = (system_prompt or "").strip() or default_system
    tpl = (user_prompt_template or "").strip() or default_template

    # Safe placeholder substitution (avoids Python .format() injection/KeyError on arbitrary user braces)
    prompt = tpl.replace("{clip_text}", str(clip_text)).replace("{hook_reason}", str(hook_reason))
    if "{clip_text}" not in tpl:
        prompt = f"{prompt}\n\nTranscript:\n\"{clip_text}\"\nProposed hook: {hook_reason}"

    response_text = query_ollama(prompt, system=sys_p)
    parsed = extract_json(response_text)

    if isinstance(parsed, dict) and "overall_score" in parsed:
        return parsed

    # Deterministic fallback
    return {
        "hook_score": 4,
        "completeness_score": 4,
        "overall_score": 8,
        "is_acceptable": True,
        "critique": "The clip maintains clear focus and narrative coherence.",
        "suggestion": "Good to export.",
        "_fallback": True
    }

def generate_clip_social_metadata(clip_text: str, summary: str) -> Dict[str, Any]:
    """
    Generate catchy viral titles, caption, and relevant hashtags.
    """
    system_prompt = (
        "You are a top social media manager. Generate viral marketing metadata for this clip. "
        "Respond ONLY with a JSON object."
    )

    prompt = f"""Transcript: \"{clip_text}\"
Summary: \"{summary}\"

Return JSON with:
{{
  "title": "<Catchy click-worthy title, max 60 chars>",
  "caption": "<Engaging caption with call-to-action for Shorts/TikTok, max 200 chars>",
  "hashtags": "<5 relevant hashtags space-separated starting with #>"
}}"""

    response_text = query_ollama(prompt, system=system_prompt)
    parsed = extract_json(response_text)

    if isinstance(parsed, dict) and "title" in parsed:
        return parsed

    return {
        "title": "Why Multi-Agent AI Changes Everything",
        "caption": "The future of automated video creation is here. Watch till the end! #shorts",
        "hashtags": "#AI #Automation #Productivity #VideoEditing #TechTrends",
        "_fallback": True
    }
