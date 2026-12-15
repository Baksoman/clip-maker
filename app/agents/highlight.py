import logging
from typing import List, Dict, Any
from app.services.llm import find_candidate_highlights

logger = logging.getLogger(__name__)

def _snap_to_sentence_end(segments: List[Dict[str, Any]], start_t: float, target_end: float, min_dur: float, max_dur: float) -> float:
    """Snap end_time to the nearest segment/sentence boundary within [min_dur, max_dur]."""
    best_end = target_end
    best_dist = float("inf")
    for seg in segments:
        s_end = float(seg.get("end", 0.0))
        dur = s_end - start_t
        if min_dur <= dur <= max_dur:
            dist = abs(s_end - target_end)
            if dist < best_dist:
                best_dist = dist
                best_end = s_end
    if best_dist < float("inf"):
        return round(best_end, 2)
    return round(max(start_t + min_dur, min(target_end, start_t + max_dur)), 2)

def find_highlights_from_transcript(
    transcript: Dict[str, Any],
    max_clips: int = 20,
    min_duration: int = 25,
    max_duration: int = 60
) -> List[Dict[str, Any]]:
    """
    Chunk transcript into ~10 minute blocks, find candidate highlights via LLM
    within [min_duration, max_duration] seconds, snap to sentence ends, and remove overlaps.
    """
    segments = transcript.get("segments", [])
    if not segments:
        return []

    # Chunk segments by ~10 minutes (600 seconds)
    chunks = []
    current_chunk = []
    chunk_start_time = 0.0

    for seg in segments:
        current_chunk.append(seg)
        seg_end = seg.get("end", 0.0)
        if seg_end - chunk_start_time >= 600.0:
            chunks.append(current_chunk)
            current_chunk = []
            chunk_start_time = seg_end

    if current_chunk:
        chunks.append(current_chunk)

    all_candidates = []
    for chunk in chunks:
        chunk_text = "\n".join([f"[{s.get('start', 0):.1f}s - {s.get('end', 0):.1f}s] {s.get('text', '')}" for s in chunk])
        start_offset = chunk[0].get("start", 0.0)
        candidates = find_candidate_highlights(
            chunk_text,
            start_offset=start_offset,
            min_duration=min_duration,
            max_duration=max_duration
        )
        all_candidates.extend(candidates)

    # Validate duration within [min_duration, max_duration] & deduplicate overlaps
    deduped = []
    for cand in all_candidates:
        c_start = max(0.0, float(cand.get("start_time", 0.0)))
        c_end = float(cand.get("end_time", 0.0))
        dur = c_end - c_start

        if dur < min_duration or dur > max_duration:
            target = c_start + max(min_duration, min(dur, max_duration))
            c_end = _snap_to_sentence_end(segments, c_start, target, min_duration, max_duration)
            cand["start_time"] = round(c_start, 2)
            cand["end_time"] = c_end

        # Check if overlaps with existing selected candidate
        overlap = False
        for existing in deduped:
            e_start = existing.get("start_time", 0.0)
            e_end = existing.get("end_time", 0.0)
            if max(c_start, e_start) < min(c_end, e_end):
                overlap = True
                break
        if not overlap:
            deduped.append(cand)
        if len(deduped) >= max_clips:
            break

    return deduped
