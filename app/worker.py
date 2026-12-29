import time
import os
import json
import logging
import traceback
from threading import Thread
from app.db import db
from app.models import Project, Job, Transcript, Clip
from app.agents.graph import build_clipsmith_graph
from app.config import Config

logger = logging.getLogger(__name__)

class ClipWorker:
    def __init__(self, app):
        self.app = app
        self.is_running = False
        self.thread = None

    def start(self):
        if not self.is_running:
            self._recover_interrupted_jobs()
            self.is_running = True
            self.thread = Thread(target=self._run_loop, daemon=True)
            self.thread.start()
            logger.info("Background ClipWorker thread started.")

    def _recover_interrupted_jobs(self):
        """Reset jobs stuck in active states after an unexpected server restart."""
        try:
            with self.app.app_context():
                stuck_jobs = Job.query.filter(
                    ~Job.step.in_(["PENDING", "DONE", "ERROR"])
                ).all()
                for j in stuck_jobs:
                    j.step = "PENDING"
                    j.progress = 0
                    j.message = "Memulihkan antrean setelah server restart..."
                if stuck_jobs:
                    db.session.commit()
                    logger.info(f"Recovered {len(stuck_jobs)} interrupted job(s) back to PENDING.")
        except Exception as e:
            logger.warning(f"Job recovery check failed: {e}")

    def _run_loop(self):
        while self.is_running:
            try:
                self._process_next_job()
            except Exception as e:
                logger.error(f"Error in worker loop: {e}\n{traceback.format_exc()}")
            time.sleep(2)

    def _process_next_job(self):
        with self.app.app_context():
            job = Job.query.filter_by(step="PENDING").order_by(Job.created_at.asc()).first()
            if not job:
                return

            project = Project.query.get(job.project_id)
            if not project:
                job.step = "ERROR"
                job.message = "Project not found"
                db.session.commit()
                return

            logger.info(f"Starting processing for Project: {project.id} ({project.title})")
            project.status = "PROCESSING"

            # Parse persisted job options if present
            existing_detail = {}
            if job.status_detail:
                try:
                    existing_detail = json.loads(job.status_detail)
                except Exception:
                    existing_detail = {}
            options = existing_detail.get("options", {})

            status_data = {
                "options": options,
                "transcript": "",
                "highlights": [],
                "edited_clips": [],
                "critic_reviews": [],
                "is_mock_transcript": False,
                "is_llm_fallback": False
            }

            try:
                # Download from URL via yt-dlp if source_url is provided
                source_url = (options.get("source_url") or "").strip()
                if source_url and (not project.video_path or not os.path.exists(project.video_path)):
                    from app.core.security import is_safe_external_url
                    if not is_safe_external_url(source_url):
                        raise ValueError("URL video tidak diizinkan (hanya URL publik http/https).")

                    job.step = "DOWNLOADING"
                    job.progress = 5
                    job.message = "Mengunduh video dari URL menggunakan yt-dlp..."
                    job.status_detail = json.dumps(status_data)
                    db.session.commit()

                    import yt_dlp
                    out_tpl = os.path.join(Config.STORAGE_TEMP, f"{project.id}_source.%(ext)s")
                    ydl_opts = {
                        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                        "outtmpl": out_tpl,
                        "merge_output_format": "mp4",
                        "quiet": True,
                        "no_warnings": True,
                        "noplaylist": True,
                    }
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        info = ydl.extract_info(source_url, download=True)
                        downloaded_path = ydl.prepare_filename(info)
                        if not os.path.exists(downloaded_path):
                            mp4_candidate = os.path.join(Config.STORAGE_TEMP, f"{project.id}_source.mp4")
                            if os.path.exists(mp4_candidate):
                                downloaded_path = mp4_candidate
                        project.video_path = downloaded_path
                        if info and info.get("title") and project.title == "Video URL":
                            project.title = info["title"][:200]
                        project.original_filename = os.path.basename(downloaded_path)
                        db.session.commit()

                job.step = "TRANSCRIBING"
                job.progress = 10
                job.message = "Mengekstrak audio dan transkripsi dengan WhisperX..."
                job.status_detail = json.dumps(status_data)
                db.session.commit()

                from app.models import User
                owner = db.session.get(User, project.user_id) if project.user_id else None
                critic_config = owner.get_critic_config() if owner else None

                graph = build_clipsmith_graph()
                initial_state = {
                    "project_id": project.id,
                    "project_title": project.title,
                    "video_path": project.video_path,
                    "language": options.get("language", Config.WHISPER_LANGUAGE),
                    "min_duration": int(options.get("min_duration", Config.DEFAULT_MIN_DURATION)),
                    "max_duration": int(options.get("max_duration", Config.DEFAULT_MAX_DURATION)),
                    "critic_config": critic_config,
                }

                # Stream execution step-by-step
                for output_step in graph.stream(initial_state):
                    for node_name, node_val in output_step.items():
                        if node_name == "transcriber":
                            transcript_data = node_val.get("transcript", {})
                            status_data["is_mock_transcript"] = bool(node_val.get("is_mock_transcript", False))
                            if transcript_data:
                                full_text = transcript_data.get("full_text", "")
                                status_data["transcript"] = full_text
                                if not project.transcript:
                                    trans_record = Transcript(
                                        project_id=project.id,
                                        language=transcript_data.get("language", "en"),
                                        full_text=full_text,
                                        segments_json=json.dumps(transcript_data.get("segments", []))
                                    )
                                    db.session.add(trans_record)
                            job.step = "TRANSCRIBING"
                            job.progress = 25
                            job.message = "Transkripsi selesai. Mencari momen viral..."
                            job.status_detail = json.dumps(status_data)
                            db.session.commit()

                        elif node_name == "highlighter":
                            candidates = node_val.get("candidate_highlights", [])
                            if node_val.get("is_llm_fallback"):
                                status_data["is_llm_fallback"] = True
                            status_data["highlights"] = [
                                {
                                    "index": i + 1,
                                    "start_time": c.get("start_time", 0.0),
                                    "end_time": c.get("end_time", 0.0),
                                    "duration": round(float(c.get("end_time", 0.0)) - float(c.get("start_time", 0.0)), 1),
                                    "summary": c.get("summary", ""),
                                    "hook_reason": c.get("hook_reason", "")
                                }
                                for i, c in enumerate(candidates)
                            ]
                            job.step = "FINDING_HIGHLIGHTS"
                            job.progress = 40
                            job.message = f"Ditemukan {len(candidates)} momen highlight potensial."
                            job.status_detail = json.dumps(status_data)
                            db.session.commit()

                        elif node_name == "critic_pre":
                            c_res = node_val.get("critic_result", {})
                            if node_val.get("is_llm_fallback"):
                                status_data["is_llm_fallback"] = True
                            job.step = "CRITIQUING"
                            job.message = f"Pre-render Critic: skor {c_res.get('overall_score', 0)}/10"
                            job.status_detail = json.dumps(status_data)
                            db.session.commit()

                        elif node_name == "editor":
                            out_video = node_val.get("rendered_clip_path")
                            sub_path = node_val.get("subtitle_ass_path")
                            
                            # Determine real clip index from graph or folder path
                            idx = node_val.get("clip_index")
                            if not idx and out_video:
                                import re
                                m = re.search(r"clip_(\d+)", out_video)
                                idx = int(m.group(1)) if m else None
                            if not idx:
                                idx = len(status_data["edited_clips"]) + 1

                            if out_video:
                                clip_entry = {
                                    "index": idx,
                                    "video_path": out_video,
                                    "subtitle_path": sub_path,
                                    "video_url": f"/api/projects/{project.id}/clips/{idx}/video"
                                }
                                # Update existing entry for this clip index (e.g. revision) or append
                                existing_pos = next((i for i, c in enumerate(status_data["edited_clips"]) if c.get("index") == idx), None)
                                if existing_pos is not None:
                                    status_data["edited_clips"][existing_pos] = clip_entry
                                else:
                                    status_data["edited_clips"].append(clip_entry)

                            job.step = "EDITING"
                            num_h = max(1, len(status_data["highlights"]))
                            job.progress = min(85, 40 + int(45 * idx / num_h))
                            job.message = f"Smart-crop 9:16 & subtitle pop-up selesai untuk klip #{idx}."
                            job.status_detail = json.dumps(status_data)
                            db.session.commit()

                        elif node_name == "critic":
                            c_res = node_val.get("critic_result", {})
                            idx = len(status_data["critic_reviews"]) + 1
                            is_acc = c_res.get("is_acceptable", False)
                            needs_rev = c_res.get("needs_revision", False)
                            status_str = "APPROVED" if is_acc else ("REVISION" if needs_rev else "REJECTED")

                            review_item = {
                                "index": idx,
                                "overall_score": c_res.get("overall_score", 0.0),
                                "is_acceptable": is_acc,
                                "needs_revision": needs_rev,
                                "status": status_str,
                                "critique": c_res.get("critique", ""),
                                "suggestion": c_res.get("suggestion", ""),
                                "steps_log": c_res.get("steps_log", [])
                            }
                            status_data["critic_reviews"].append(review_item)
                            job.step = "CRITIQUING"
                            job.message = f"Critic mengevaluasi klip #{idx}: {status_str} ({c_res.get('overall_score', 0)}/10)"
                            job.status_detail = json.dumps(status_data)
                            db.session.commit()

                        elif node_name == "metadata":
                            approved_list = node_val.get("approved_clips", [])
                            if approved_list:
                                latest_clip = approved_list[-1]
                                c_idx = latest_clip.get("clip_index", 1)
                                existing_clip = Clip.query.filter_by(
                                    project_id=project.id,
                                    clip_index=c_idx
                                ).first()

                                if not existing_clip:
                                    clip_obj = Clip(
                                        project_id=project.id,
                                        clip_index=c_idx,
                                        start_time=latest_clip.get("start_time", 0.0),
                                        end_time=latest_clip.get("end_time", 0.0),
                                        duration=latest_clip.get("duration", 0.0),
                                        summary=latest_clip.get("summary", ""),
                                        hook_reason=latest_clip.get("hook_reason", ""),
                                        critic_score=latest_clip.get("critic_score", 0.0),
                                        critic_feedback=latest_clip.get("critic_feedback", "{}"),
                                        revision_count=latest_clip.get("revision_count", 0),
                                        is_approved=True,
                                        clip_status="APPROVED",
                                        video_path=latest_clip.get("video_path"),
                                        subtitle_path=latest_clip.get("subtitle_path"),
                                        layout_mode=latest_clip.get("layout_mode", "AUTO"),
                                        title=latest_clip.get("title"),
                                        caption=latest_clip.get("caption"),
                                        hashtags=latest_clip.get("hashtags")
                                    )
                                    db.session.add(clip_obj)
                                    db.session.commit()

                # Completion
                saved_clips_count = Clip.query.filter_by(project_id=project.id).count()
                project.status = "COMPLETED"
                job.step = "DONE"
                job.progress = 100
                job.message = f"Berhasil membuat {saved_clips_count} klip video vertikal!"
                job.status_detail = json.dumps(status_data)
                db.session.commit()
                logger.info(f"Project {project.id} finished with {saved_clips_count} clips.")

            except Exception as e:
                db.session.rollback()
                err_trace = traceback.format_exc()
                logger.error(f"Pipeline error for project {project.id}: {err_trace}")
                project.status = "FAILED"
                job.step = "ERROR"
                job.message = f"Pipeline gagal: {str(e)}"
                job.error_log = err_trace
                db.session.commit()

            finally:
                # Hapus video sumber dari temp hanya jika CLEANUP_TEMP=True (jika False, re-render manual tetap tersedia)
                if Config.CLEANUP_TEMP:
                    try:
                        if project.video_path and os.path.exists(project.video_path):
                            os.remove(project.video_path)
                            logger.info(f"Cleaned up temporary uploaded video: {project.video_path}")
                    except Exception as del_err:
                        logger.warning(f"Could not remove temp video: {del_err}")

                # Clean up temporary audio file
                try:
                    temp_audio = os.path.join(Config.STORAGE_TEMP, f"{project.id}_audio.wav")
                    if os.path.exists(temp_audio):
                        os.remove(temp_audio)
                except Exception:
                    pass

                # Free VRAM: unload Ollama model weights & clear PyTorch CUDA cache
                try:
                    from app.services.llm import unload_ollama_model
                    unload_ollama_model()
                except Exception:
                    pass

                try:
                    from app.core.gpu import clean_memory
                    clean_memory()
                except Exception:
                    pass

