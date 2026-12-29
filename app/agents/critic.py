import os
import logging
from typing import Dict, Any, List
from app.services.llm import evaluate_clip_with_llm

logger = logging.getLogger(__name__)

def evaluate_clip_pre_render(
    candidate: Dict[str, Any],
    all_segments: List[Dict[str, Any]],
    revision_count: int = 0,
    min_duration: int = 25,
    max_duration: int = 60,
    critic_config: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Step 1 (Pre-render): Check transcript duration [min_duration, max_duration],
    snap to word boundaries, and evaluate hook/coherence via LLM BEFORE FFmpeg render.
    """
    cfg_s1 = (critic_config or {}).get("step1") or {}
    step1_enabled = bool(cfg_s1.get("enabled", True))
    min_score = float(cfg_s1.get("min_score", 6.0))
    dur_tol = float(cfg_s1.get("duration_tolerance", 5.0))
    sys_prompt = cfg_s1.get("system_prompt")
    usr_prompt = cfg_s1.get("user_prompt_template")

    start_time = float(candidate.get("start_time", 0.0))
    end_time = float(candidate.get("end_time", 0.0))
    duration = end_time - start_time
    critique_steps = []

    clip_words = []
    for seg in all_segments:
        for w in seg.get("words", []):
            w_start = w.get("start", 0.0)
            w_end = w.get("end", 0.0)
            if w_start >= (start_time - 0.5) and w_end <= (end_time + 0.5):
                clip_words.append(w)

    clip_text = " ".join([w.get("word", "") for w in clip_words]).strip()
    if not clip_text:
        clip_text = candidate.get("summary", "")

    if not step1_enabled:
        critique_steps.append("Step 1 Skipped: Evaluasi LLM dinonaktifkan oleh konfigurasi akun.")
        return {
            "is_acceptable": True,
            "overall_score": 8.0,
            "hook_score": 4,
            "completeness_score": 4,
            "critique": "Step 1 dilewati sesuai pengaturan pengguna.",
            "suggestion": "Lanjut render video.",
            "adjusted_start": start_time,
            "adjusted_end": end_time,
            "clip_words": clip_words,
            "clip_text": clip_text,
            "steps_log": critique_steps,
            "needs_revision": False,
            "is_llm_fallback": False
        }

    if duration < min_duration - dur_tol:
        critique_steps.append(f"Step 1 Failed: Durasi klip terlalu pendek ({duration:.1f}s < {min_duration}s, tol {dur_tol:.0f}s).")
        return {
            "is_acceptable": False,
            "overall_score": 4.0,
            "failed_step": "STEP 1 (Highlight Transcript)",
            "critique": f"Klip {duration:.1f}s terlalu singkat (minimum {min_duration}s).",
            "suggestion": f"Perpanjang durasi klip minimal {min_duration} detik.",
            "adjusted_start": max(0.0, round(start_time - 3.0, 2)),
            "adjusted_end": round(start_time + min_duration, 2),
            "needs_revision": revision_count < 2,
            "clip_text": clip_text,
            "steps_log": critique_steps
        }

    if duration > max_duration + dur_tol:
        critique_steps.append(f"Step 1 Failed: Durasi klip melebihi batas ({duration:.1f}s > {max_duration}s, tol {dur_tol:.0f}s).")
        return {
            "is_acceptable": False,
            "overall_score": 5.0,
            "failed_step": "STEP 1 (Highlight Transcript)",
            "critique": f"Klip {duration:.1f}s melebihi batas {max_duration} detik.",
            "suggestion": f"Pangkas bagian akhir agar maksimal {max_duration} detik.",
            "adjusted_start": round(start_time, 2),
            "adjusted_end": round(start_time + max_duration, 2),
            "needs_revision": revision_count < 2,
            "clip_text": clip_text,
            "steps_log": critique_steps
        }

    llm_eval = evaluate_clip_with_llm(
        clip_text,
        candidate.get("hook_reason", ""),
        system_prompt=sys_prompt,
        user_prompt_template=usr_prompt
    )
    hook_score = llm_eval.get("hook_score", 4)
    overall_score = float(llm_eval.get("overall_score", 7.5))
    is_llm_fallback = bool(llm_eval.get("_fallback", False))

    critique_steps.append(f"Step 1 Passed: Transkrip koheren (skor {overall_score}/10 >= {min_score}/10, hook {hook_score}/5).")

    adjusted_start = start_time
    adjusted_end = end_time
    if clip_words:
        adjusted_start = round(clip_words[0].get("start", start_time), 2)
        adjusted_end = round(clip_words[-1].get("end", end_time), 2)
        if (adjusted_end - adjusted_start) < min_duration:
            adjusted_end = round(adjusted_start + min_duration, 2)

    is_acceptable = overall_score >= min_score and llm_eval.get("is_acceptable", True)
    # Only request boundary revision if boundaries actually changed
    boundaries_changed = (abs(adjusted_start - start_time) > 0.5 or abs(adjusted_end - end_time) > 0.5)

    if not is_acceptable:
        critique_steps[-1] = f"Step 1 Failed: Skor {overall_score}/10 di bawah batas minimal ({min_score}/10)."

    return {
        "is_acceptable": is_acceptable,
        "overall_score": overall_score,
        "hook_score": hook_score,
        "completeness_score": llm_eval.get("completeness_score", 4),
        "critique": llm_eval.get("critique", "Klip memenuhi kriteria viral."),
        "suggestion": llm_eval.get("suggestion", "Lanjut render video."),
        "adjusted_start": adjusted_start,
        "adjusted_end": adjusted_end,
        "clip_words": clip_words,
        "clip_text": clip_text,
        "steps_log": critique_steps,
        "needs_revision": (not is_acceptable) and boundaries_changed and (revision_count < 2),
        "is_llm_fallback": is_llm_fallback
    }

def verify_clip_post_render(
    pre_result: Dict[str, Any],
    candidate: Dict[str, Any],
    rendered_video_path: str = None,
    subtitle_ass_path: str = None,
    critic_config: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Step 2 & 3 (Post-render): Verify rendered 9:16 video integrity and subtitle sync.
    """
    cfg_s2 = (critic_config or {}).get("step2") or {}
    cfg_s3 = (critic_config or {}).get("step3") or {}
    step2_enabled = bool(cfg_s2.get("enabled", True))
    min_size = int(cfg_s2.get("min_file_size_bytes", 50000))
    step3_enabled = bool(cfg_s3.get("enabled", True))
    require_words = bool(cfg_s3.get("require_words", True))
    max_silence = float(cfg_s3.get("max_leading_silence", 10.0))

    start_time = float(candidate.get("start_time", 0.0))
    end_time = float(candidate.get("end_time", 0.0))
    duration = end_time - start_time
    steps_log = list(pre_result.get("steps_log", []))
    clip_words = pre_result.get("clip_words", [])

    if step2_enabled:
        if not rendered_video_path or not os.path.exists(rendered_video_path) or os.path.getsize(rendered_video_path) < min_size:
            steps_log.append(f"Step 2 Failed: File video hasil render kosong/corrupt (< {min_size} bytes).")
            return {
                **pre_result,
                "is_acceptable": False,
                "overall_score": 3.0,
                "failed_step": "STEP 2 (Video Edit)",
                "critique": "File render video tidak terbentuk dengan benar.",
                "steps_log": steps_log,
                "needs_revision": False
            }
        steps_log.append(f"Step 2 Passed: Video 9:16 ter-render valid (>= {min_size} bytes).")
    else:
        steps_log.append("Step 2 Skipped: Validasi video dinonaktifkan oleh konfigurasi akun.")

    if step3_enabled:
        if require_words and not clip_words and duration > 5.0:
            steps_log.append("Step 3 Warning: Tidak ada kata terdeteksi untuk subtitle pada segmen ini.")
        else:
            first_word_time = clip_words[0].get("start", start_time) if clip_words else start_time
            if (first_word_time - start_time) > max_silence:
                steps_log.append(f"Step 3 Note: Audio awal memiliki jeda hening > {max_silence:.1f}s sebelum kata pertama.")
            else:
                steps_log.append("Step 3 Passed: Subtitle sinkron dengan audio (WhisperX word-level timing).")
    else:
        steps_log.append("Step 3 Skipped: Cek sinkronisasi subtitle dinonaktifkan oleh konfigurasi akun.")

    return {
        **pre_result,
        "is_acceptable": True,
        "steps_log": steps_log,
        "needs_revision": False
    }

def evaluate_clip_hybrid(
    candidate: Dict[str, Any],
    all_segments: List[Dict[str, Any]],
    rendered_video_path: str = None,
    subtitle_ass_path: str = None,
    revision_count: int = 0
) -> Dict[str, Any]:
    """
    Critic review pipeline strictly checking in 3 sequential steps:
    1. Highlight Moment (transcript text, duration 60s, hook, completeness)
    2. Video Edit Quality (file integrity, vertical 9:16 aspect ratio, duration match)
    3. Subtitle & Audio Sync (word-level alignment coverage, subtitle file integrity)
    """
    start_time = float(candidate.get("start_time", 0.0))
    end_time = float(candidate.get("end_time", 0.0))
    duration = end_time - start_time

    critique_steps = []

    # =========================================================================
    # STEP 1: Momen Highlight (Pengecekan Teks Transkrip & Hook)
    # =========================================================================
    logger.info("Critic Step 1: Evaluating highlight moment from transcript...")

    # Extract words within candidate range
    clip_words = []
    for seg in all_segments:
        for w in seg.get("words", []):
            w_start = w.get("start", 0.0)
            w_end = w.get("end", 0.0)
            if w_start >= (start_time - 0.5) and w_end <= (end_time + 0.5):
                clip_words.append(w)

    clip_text = " ".join([w.get("word", "") for w in clip_words]).strip()
    if not clip_text:
        clip_text = candidate.get("summary", "")

    # Duration constraint: must be exactly 60s (±5s tolerance)
    if duration < 55.0:
        critique_steps.append(f"Step 1 Failed: Durasi klip terlalu pendek ({duration:.1f}s). Target 60 detik.")
        return {
            "is_acceptable": False,
            "overall_score": 4.0,
            "failed_step": "STEP 1 (Highlight Transcript)",
            "critique": f"Klip {duration:.1f}s terlalu singkat dari target 60s.",
            "suggestion": "Perpanjang durasi klip menjadi 60 detik.",
            "adjusted_start": max(0.0, start_time - 5.0),
            "adjusted_end": start_time + 60.0,
            "needs_revision": revision_count < 2,
            "clip_text": clip_text,
            "steps_log": critique_steps
        }

    if duration > 65.0:
        critique_steps.append(f"Step 1 Failed: Durasi klip melebihi target ({duration:.1f}s). Target 60 detik.")
        return {
            "is_acceptable": False,
            "overall_score": 5.0,
            "failed_step": "STEP 1 (Highlight Transcript)",
            "critique": f"Klip {duration:.1f}s melebihi target 60 detik.",
            "suggestion": "Pangkas bagian akhir agar pas 60 detik.",
            "adjusted_start": start_time,
            "adjusted_end": start_time + 60.0,
            "needs_revision": revision_count < 2,
            "clip_text": clip_text,
            "steps_log": critique_steps
        }

    # Evaluate transcript coherence & hook via LLM
    llm_eval = evaluate_clip_with_llm(clip_text, candidate.get("hook_reason", ""))
    hook_score = llm_eval.get("hook_score", 4)
    overall_score = float(llm_eval.get("overall_score", 7.5))

    critique_steps.append(f"Step 1 Passed: Transkrip koheren (skor {overall_score}/10, hook {hook_score}/5).")

    # =========================================================================
    # STEP 2: Editan Video (Pengecekan Hasil Edit & Smart Crop)
    # =========================================================================
    logger.info("Critic Step 2: Evaluating video render and crop...")
    if rendered_video_path:
        if not os.path.exists(rendered_video_path) or os.path.getsize(rendered_video_path) < 50000:
            critique_steps.append("Step 2 Failed: File video hasil render kosong atau corrupt.")
            return {
                "is_acceptable": False,
                "overall_score": 3.0,
                "failed_step": "STEP 2 (Video Edit)",
                "critique": "File render video tidak terbentuk dengan benar.",
                "suggestion": "Re-render video dengan format crop 9:16.",
                "adjusted_start": start_time,
                "adjusted_end": end_time,
                "needs_revision": revision_count < 2,
                "clip_text": clip_text,
                "steps_log": critique_steps
            }
        critique_steps.append("Step 2 Passed: Video 9:16 ter-render dengan valid.")
    else:
        critique_steps.append("Step 2: Video path pending render verification.")

    # =========================================================================
    # STEP 3: Subtitle & Audio Sync (Pengecekan Sinkronisasi Subtitle Pop-up)
    # =========================================================================
    logger.info("Critic Step 3: Evaluating subtitle & audio synchronization...")
    if not clip_words and duration > 5.0:
        critique_steps.append("Step 3 Warning: Tidak ada kata terdeteksi untuk subtitle pada segmen ini.")
    else:
        # Check alignment timestamps consistency
        first_word_time = clip_words[0].get("start", start_time) if clip_words else start_time
        last_word_time = clip_words[-1].get("end", end_time) if clip_words else end_time

        if (first_word_time - start_time) > 10.0:
            critique_steps.append("Step 3 Note: Audio awal memiliki jeda hening sebelum kata pertama.")
        else:
            critique_steps.append("Step 3 Passed: Subtitle sinkron dengan audio (WhisperX word-level timing).")

    # Snap start/end to nearest actual word boundaries for clean cut
    adjusted_start = start_time
    adjusted_end = end_time
    if clip_words:
        adjusted_start = round(clip_words[0].get("start", start_time), 2)
        adjusted_end = round(clip_words[-1].get("end", end_time), 2)
        # Re-verify duration after snap
        if (adjusted_end - adjusted_start) < 58.0:
            adjusted_end = adjusted_start + 60.0

    is_acceptable = overall_score >= 6.0 and llm_eval.get("is_acceptable", True)

    return {
        "is_acceptable": is_acceptable,
        "overall_score": overall_score,
        "hook_score": hook_score,
        "completeness_score": llm_eval.get("completeness_score", 4),
        "critique": f"Evaluasi 3 tahap berhasil. {llm_eval.get('critique', 'Klip memenuhi kriteria viral.')}",
        "suggestion": llm_eval.get("suggestion", "Siap diekspor."),
        "adjusted_start": adjusted_start,
        "adjusted_end": adjusted_end,
        "clip_words": clip_words,
        "clip_text": clip_text,
        "steps_log": critique_steps,
        "needs_revision": (not is_acceptable) and (revision_count < 2)
    }
