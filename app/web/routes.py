import hmac
import io
import json
import logging
import os
import re
import secrets
import shutil
import time
import zipfile
from urllib.parse import urlencode

import requests
from flask import (
    Blueprint,
    Response,
    current_app,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    stream_with_context,
    url_for,
)
from werkzeug.utils import secure_filename

from app.config import Config
from app.core.security import (
    check_rate_limit,
    get_current_user,
    is_path_within,
    is_safe_external_url,
    is_safe_next_url,
    login_required,
    verify_csrf_request,
)
from app.db import db
from app.models import Clip, DEFAULT_CRITIC_CONFIG, Job, Project, User

logger = logging.getLogger(__name__)

web_bp = Blueprint("web", __name__)

ALLOWED_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "webm"}
ALLOWED_LANGUAGES = {"auto", "id", "en"}
ALLOWED_LAYOUTS = {"AUTO", "SINGLE_SPEAKER", "PODCAST_SPLIT", "STREAMING", "CENTER_CROP"}
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _get_owned_project(project_id, user):
    if not user:
        return None
    return Project.query.filter_by(id=project_id, user_id=user.id).first()


def _get_owned_clip(clip_id, user):
    if not user:
        return None, None
    clip = db.session.get(Clip, clip_id)
    if not clip:
        return None, None
    project = Project.query.filter_by(id=clip.project_id, user_id=user.id).first()
    if not project:
        return None, None
    return clip, project


def _safe_folder_name(project: Project) -> str:
    return "".join([c for c in (project.title or "") if c.isalnum() or c in (" ", "-", "_")]).strip() or project.id


def _find_clip_video_path(project: Project, clip_index: int, clip: Clip = None):
    candidates = []
    if clip and clip.video_path:
        candidates.append(clip.video_path)

    safe_folder = _safe_folder_name(project)
    candidates.extend([
        os.path.join(Config.STORAGE_RESULTS, safe_folder, f"clip_{clip_index}", "video.mp4"),
        os.path.join(Config.STORAGE_RESULTS, project.id, f"clip_{clip_index}", "video.mp4"),
    ])

    job = Job.query.filter_by(project_id=project.id).order_by(Job.id.desc()).first()
    if job and job.status_detail:
        try:
            sdata = json.loads(job.status_detail)
            for ec in sdata.get("edited_clips", []):
                if ec.get("index") == clip_index or str(ec.get("video_url", "")).endswith(f"/{clip_index}/video"):
                    if ec.get("video_path"):
                        candidates.append(ec.get("video_path"))
        except Exception:
            pass

    for p in candidates:
        if p and is_path_within(p, Config.STORAGE_RESULTS) and os.path.isfile(p):
            return p
    return None


def _google_redirect_uri() -> str:
    if Config.GOOGLE_REDIRECT_URI:
        return Config.GOOGLE_REDIRECT_URI
    return url_for("web.auth_google_callback", _external=True)


def _client_ip() -> str:
    return request.remote_addr or "unknown"


@web_bp.before_request
def enforce_csrf():
    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        if not verify_csrf_request():
            if request.path.startswith("/api/"):
                return jsonify({"error": "Token CSRF tidak valid. Muat ulang halaman."}), 403
            return render_template("login.html", error="Sesi formulir kadaluarsa. Silakan coba lagi."), 403


# =============================================================================
# AUTHENTICATION (Manual + Google OAuth 2.0)
# =============================================================================

@web_bp.route("/login", methods=["GET", "POST"])
def login():
    if get_current_user():
        return redirect(url_for("web.index"))

    next_url = request.values.get("next", "")
    if not is_safe_next_url(next_url):
        next_url = url_for("web.index")

    if request.method == "POST":
        if not check_rate_limit(f"login:{_client_ip()}", max_calls=15, window_sec=300):
            return render_template("login.html", error="Terlalu banyak percobaan login. Tunggu beberapa menit.", next_url=next_url), 429

        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""

        if not email or not password:
            return render_template("login.html", error="Email dan password wajib diisi.", next_url=next_url), 400

        user = User.query.filter_by(email=email).first()
        if not user or not user.check_password(password):
            return render_template("login.html", error="Email atau password salah.", next_url=next_url), 401

        # Prevent session fixation
        csrf = session.get("csrf_token")
        session.clear()
        session.permanent = True
        session["user_id"] = user.id
        if csrf:
            session["csrf_token"] = csrf
        else:
            session["csrf_token"] = secrets.token_urlsafe(32)

        return redirect(next_url)

    return render_template("login.html", next_url=next_url)


@web_bp.route("/register", methods=["GET", "POST"])
def register():
    if get_current_user():
        return redirect(url_for("web.index"))

    if request.method == "POST":
        if not check_rate_limit(f"register:{_client_ip()}", max_calls=10, window_sec=300):
            return render_template("register.html", error="Terlalu banyak percobaan daftar. Tunggu beberapa menit."), 429

        name = (request.form.get("name") or "").strip()[:120]
        email = (request.form.get("email") or "").strip().lower()[:255]
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm_password") or ""

        if not name or not email or not password:
            return render_template("register.html", error="Semua field wajib diisi."), 400
        if not EMAIL_RE.match(email):
            return render_template("register.html", error="Format email tidak valid."), 400
        if len(password) < 8:
            return render_template("register.html", error="Password minimal 8 karakter."), 400
        if password != confirm:
            return render_template("register.html", error="Konfirmasi password tidak cocok."), 400
        if User.query.filter_by(email=email).first():
            return render_template("register.html", error="Email sudah terdaftar. Silakan login."), 409

        user = User(email=email, name=name)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        session.clear()
        session.permanent = True
        session["user_id"] = user.id
        session["csrf_token"] = secrets.token_urlsafe(32)
        return redirect(url_for("web.index"))

    return render_template("register.html")


@web_bp.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("web.login"))


@web_bp.route("/auth/google")
def auth_google():
    client_id = current_app.config.get("GOOGLE_CLIENT_ID")
    client_secret = current_app.config.get("GOOGLE_CLIENT_SECRET")
    if not client_id or not client_secret:
        return render_template(
            "login.html",
            error="Login Google belum dikonfigurasi. Isi GOOGLE_CLIENT_ID dan GOOGLE_CLIENT_SECRET di file .env."
        ), 503

    state = secrets.token_urlsafe(32)
    session["oauth_state"] = state
    params = {
        "client_id": client_id,
        "redirect_uri": _google_redirect_uri(),
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "access_type": "online",
        "prompt": "select_account",
    }
    return redirect(f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}")


@web_bp.route("/auth/google/callback")
def auth_google_callback():
    expected_state = session.pop("oauth_state", None)
    received_state = request.args.get("state", "")
    if not expected_state or not received_state or not hmac.compare_digest(expected_state, received_state):
        return render_template("login.html", error="Validasi state OAuth gagal. Silakan coba lagi."), 400

    if request.args.get("error"):
        return render_template("login.html", error="Login Google dibatalkan atau ditolak."), 400

    code = request.args.get("code", "")
    if not code:
        return render_template("login.html", error="Kode otorisasi Google tidak ditemukan."), 400

    try:
        token_resp = requests.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": code,
                "client_id": current_app.config.get("GOOGLE_CLIENT_ID"),
                "client_secret": current_app.config.get("GOOGLE_CLIENT_SECRET"),
                "redirect_uri": _google_redirect_uri(),
                "grant_type": "authorization_code",
            },
            timeout=15,
        )
        token_resp.raise_for_status()
        tokens = token_resp.json()
        access_token = tokens.get("access_token")
        if not access_token:
            return render_template("login.html", error="Gagal mendapatkan token dari Google."), 400

        userinfo_resp = requests.get(
            "https://openidconnect.googleapis.com/v1/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
            timeout=15,
        )
        userinfo_resp.raise_for_status()
        info = userinfo_resp.json()
    except Exception as e:
        logger.warning(f"Google OAuth exchange failed: {e}")
        return render_template("login.html", error="Gagal memverifikasi akun Google. Coba lagi."), 502

    email = (info.get("email") or "").strip().lower()
    google_id = str(info.get("sub") or "").strip()
    if not email or not google_id or not info.get("email_verified"):
        return render_template("login.html", error="Email akun Google belum terverifikasi."), 403

    user = User.query.filter_by(google_id=google_id).first()
    if not user:
        user = User.query.filter_by(email=email).first()
        if user:
            user.google_id = google_id
        else:
            user = User(
                email=email,
                name=(info.get("name") or email.split("@")[0])[:120],
                google_id=google_id,
                avatar_url=(info.get("picture") or "")[:512] or None,
            )
            db.session.add(user)
    if info.get("picture"):
        user.avatar_url = str(info.get("picture"))[:512]
    db.session.commit()

    session.clear()
    session.permanent = True
    session["user_id"] = user.id
    session["csrf_token"] = secrets.token_urlsafe(32)
    return redirect(url_for("web.index"))


# =============================================================================
# MAIN PAGES
# =============================================================================

@web_bp.route("/")
@login_required
def index():
    user = get_current_user()
    recent_projects = (
        Project.query.filter_by(user_id=user.id)
        .order_by(Project.created_at.desc())
        .limit(8)
        .all()
    )
    critic_config = user.get_critic_config()
    return render_template("index.html", projects=recent_projects, critic_config=critic_config)


@web_bp.route("/settings")
@login_required
def settings():
    user = get_current_user()
    return render_template(
        "settings.html",
        critic_config=user.get_critic_config(),
        default_critic_config=DEFAULT_CRITIC_CONFIG,
    )


@web_bp.route("/api/settings/critic", methods=["GET", "POST", "PUT"])
@login_required
def api_critic_settings():
    user = get_current_user()
    if request.method == "GET":
        return jsonify({"critic_config": user.get_critic_config(), "defaults": DEFAULT_CRITIC_CONFIG})

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Payload JSON tidak valid."}), 400

    saved = user.set_critic_config(data)
    db.session.commit()
    return jsonify({"success": True, "critic_config": saved, "message": "Konfigurasi penilaian berhasil disimpan."})


@web_bp.route("/api/settings/critic/reset", methods=["POST"])
@login_required
def api_reset_critic_settings():
    user = get_current_user()
    user.critic_config_json = None
    db.session.commit()
    return jsonify({
        "success": True,
        "critic_config": user.get_critic_config(),
        "message": "Kriteria penilaian dikembalikan ke default."
    })


@web_bp.route("/clips")
@login_required
def view_clips():
    """Clips gallery page: lists current user's projects and clips."""
    user = get_current_user()
    selected_project_id = request.args.get("project")
    projects = (
        Project.query.filter_by(user_id=user.id)
        .order_by(Project.created_at.desc())
        .all()
    )
    selected_project = None
    clips = []

    if selected_project_id:
        selected_project = _get_owned_project(selected_project_id, user)
        if selected_project:
            clips = (
                Clip.query.filter_by(project_id=selected_project.id)
                .order_by(Clip.clip_index.asc())
                .all()
            )

    return render_template(
        "clips.html",
        projects=projects,
        selected_project=selected_project,
        clips=clips
    )


@web_bp.route("/upload", methods=["POST"])
@login_required
def upload_video():
    user = get_current_user()
    try:
        video_url = (request.form.get("video_url") or "").strip()
        file = request.files.get("video")
        has_file = bool(file and file.filename)

        if not has_file and not video_url:
            return jsonify({"error": "Pilih file video atau masukkan URL video."}), 400

        if has_file and not allowed_file(file.filename):
            return jsonify({"error": "Format video tidak valid. Gunakan MP4, MOV, AVI, MKV, atau WEBM"}), 400

        if not has_file and not is_safe_external_url(video_url):
            return jsonify({"error": "URL video tidak valid atau tidak diizinkan (gunakan URL publik http/https)."}), 400

        language = (request.form.get("language") or Config.WHISPER_LANGUAGE).strip().lower()
        if language not in ALLOWED_LANGUAGES:
            language = "auto"

        try:
            min_dur = max(10, min(120, int(request.form.get("min_duration") or Config.DEFAULT_MIN_DURATION)))
            max_dur = max(min_dur, min(180, int(request.form.get("max_duration") or Config.DEFAULT_MAX_DURATION)))
        except (TypeError, ValueError):
            return jsonify({"error": "Durasi harus berupa angka yang valid."}), 400

        if has_file:
            title = (request.form.get("title") or "").strip()[:200] or file.filename.rsplit(".", 1)[0][:200]
            safe_name = secure_filename(file.filename) or "video.mp4"
        else:
            title = (request.form.get("title") or "").strip()[:200] or "Video URL"
            safe_name = "url_download.mp4"

        project = Project(
            user_id=user.id,
            title=title,
            original_filename=safe_name,
            video_path="",
            status="QUEUED"
        )
        db.session.add(project)
        db.session.flush()

        if has_file:
            save_filename = f"{project.id}_{safe_name}"
            save_path = os.path.join(Config.STORAGE_TEMP, save_filename)
            if not is_path_within(save_path, Config.STORAGE_TEMP):
                db.session.rollback()
                return jsonify({"error": "Nama file tidak valid."}), 400
            file.save(save_path)
            project.video_path = save_path

        options = {
            "language": language,
            "min_duration": min_dur,
            "max_duration": max_dur,
            "source_url": video_url if not has_file else ""
        }

        job = Job(
            project_id=project.id,
            step="PENDING",
            progress=0,
            message="Menunggu antrean worker...",
            status_detail=json.dumps({"options": options})
        )
        db.session.add(job)
        db.session.commit()

        return redirect(url_for("web.view_job", project_id=project.id))

    except Exception as e:
        logger.exception(f"Upload error: {e}")
        db.session.rollback()
        return jsonify({"error": "Terjadi kesalahan saat mengunggah video."}), 500


@web_bp.route("/projects/<project_id>")
@login_required
def view_job(project_id):
    user = get_current_user()
    project = _get_owned_project(project_id, user)
    if not project:
        return "Proyek tidak ditemukan", 404
    job = Job.query.filter_by(project_id=project.id).order_by(Job.id.desc()).first()
    return render_template("job.html", project=project, job=job, critic_config=user.get_critic_config())


@web_bp.route("/projects/<project_id>/results")
@login_required
def view_results(project_id):
    user = get_current_user()
    if not _get_owned_project(project_id, user):
        return "Proyek tidak ditemukan", 404
    return redirect(url_for("web.view_clips", project=project_id))


@web_bp.route("/api/projects/<project_id>/status")
@login_required
def project_status(project_id):
    user = get_current_user()
    if not _get_owned_project(project_id, user):
        return jsonify({"error": "Project not found"}), 404
    db.session.expire_all()
    job = Job.query.filter_by(project_id=project_id).order_by(Job.id.desc()).first()
    if not job:
        return jsonify({"error": "Job not found"}), 404
    resp = jsonify(job.to_dict())
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@web_bp.route("/api/projects/<project_id>/stream")
@login_required
def status_stream(project_id):
    user = get_current_user()
    if not _get_owned_project(project_id, user):
        return jsonify({"error": "Project not found"}), 404

    def event_stream():
        last_step = None
        last_progress = None
        last_message = None
        last_detail_len = 0
        while True:
            db.session.expire_all()
            job = Job.query.filter_by(project_id=project_id).order_by(Job.id.desc()).first()
            if job:
                cur_detail_len = len(job.status_detail or "")
                if (
                    job.step != last_step
                    or job.progress != last_progress
                    or job.message != last_message
                    or cur_detail_len != last_detail_len
                ):
                    last_step = job.step
                    last_progress = job.progress
                    last_message = job.message
                    last_detail_len = cur_detail_len
                    yield f"data: {json.dumps(job.to_dict())}\n\n"
                if job.step in ("DONE", "ERROR"):
                    break
            time.sleep(1)

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "X-Accel-Buffering": "no"
        }
    )


@web_bp.route("/api/projects/<project_id>/clips/<int:clip_index>/video")
@login_required
def get_project_clip_video(project_id, clip_index):
    user = get_current_user()
    project = _get_owned_project(project_id, user)
    if not project:
        return "Video not found", 404
    clip = Clip.query.filter_by(project_id=project.id, clip_index=clip_index).first()
    path = _find_clip_video_path(project, clip_index, clip)
    if path:
        return send_file(path, mimetype="video/mp4", conditional=True)
    return "Video not found", 404


@web_bp.route("/api/projects/<project_id>/clips/<int:clip_index>/download")
@login_required
def download_project_clip(project_id, clip_index):
    user = get_current_user()
    project = _get_owned_project(project_id, user)
    if not project:
        return "Video not found", 404
    clip = Clip.query.filter_by(project_id=project.id, clip_index=clip_index).first()
    path = _find_clip_video_path(project, clip_index, clip)
    if path:
        safe_title = secure_filename((clip.title if clip else None) or f"clip_{clip_index}") or f"clip_{clip_index}"
        if not safe_title.endswith(".mp4"):
            safe_title = f"{safe_title}.mp4"
        return send_file(path, mimetype="video/mp4", as_attachment=True, download_name=safe_title, conditional=True)
    return "Video not found", 404


@web_bp.route("/api/clips/<int:clip_id>/video")
@login_required
def get_clip_video(clip_id):
    user = get_current_user()
    clip, project = _get_owned_clip(clip_id, user)
    if not clip or not project:
        return "Video not found", 404
    path = _find_clip_video_path(project, clip.clip_index, clip)
    if path:
        return send_file(path, mimetype="video/mp4", conditional=True)
    return "Video not found", 404


@web_bp.route("/api/clips/<int:clip_id>/download")
@login_required
def download_clip(clip_id):
    user = get_current_user()
    clip, project = _get_owned_clip(clip_id, user)
    if not clip or not project:
        return "Video not found", 404
    path = _find_clip_video_path(project, clip.clip_index, clip)
    if path:
        safe_title = secure_filename(clip.title or f"clip_{clip.clip_index}") or f"clip_{clip.clip_index}"
        if not safe_title.endswith(".mp4"):
            safe_title = f"{safe_title}.mp4"
        return send_file(path, mimetype="video/mp4", as_attachment=True, download_name=safe_title, conditional=True)
    return "Video not found", 404


@web_bp.route("/api/clips/<int:clip_id>/rerender", methods=["POST"])
@login_required
def rerender_clip(clip_id):
    """Manual trim, subtitle text edit, and layout mode override for a single clip."""
    user = get_current_user()
    clip, project = _get_owned_clip(clip_id, user)
    if not clip or not project:
        return jsonify({"success": False, "error": "Klip tidak ditemukan."}), 404

    if not project.video_path or not is_path_within(project.video_path, Config.STORAGE_TEMP) or not os.path.exists(project.video_path):
        return jsonify({
            "success": False,
            "error": "Video sumber sudah dihapus dari storage/temp. Set CLEANUP_TEMP=False di .env untuk re-render manual."
        }), 400

    data = request.get_json(silent=True) or {}
    try:
        start_t = max(0.0, float(data.get("start_time", clip.start_time)))
        end_t = float(data.get("end_time", clip.end_time))
        if end_t <= start_t + 1.0:
            return jsonify({"success": False, "error": "end_time harus minimal 1 detik lebih besar dari start_time."}), 400
        if (end_t - start_t) > 300.0:
            return jsonify({"success": False, "error": "Durasi klip maksimal 300 detik."}), 400

        layout_mode = str(data.get("layout_mode") or clip.layout_mode or "AUTO").upper()
        if layout_mode not in ALLOWED_LAYOUTS:
            layout_mode = "AUTO"
        edited_text = str(data.get("subtitle_text") or "").strip()[:10000]

        words_in_range = []
        if project.transcript:
            for seg in project.transcript.get_segments():
                for w in seg.get("words", []):
                    if w.get("start", 0) >= (start_t - 0.2) and w.get("end", 0) <= (end_t + 0.2):
                        words_in_range.append(dict(w))

        if edited_text:
            new_tokens = edited_text.split()
            if words_in_range and len(new_tokens) == len(words_in_range):
                for w_obj, tok in zip(words_in_range, new_tokens):
                    w_obj["word"] = tok
            elif new_tokens:
                span = max(0.5, (end_t - start_t) / len(new_tokens))
                words_in_range = [
                    {
                        "word": tok,
                        "start": round(start_t + i * span, 2),
                        "end": round(start_t + (i + 1) * span, 2)
                    }
                    for i, tok in enumerate(new_tokens)
                ]

        from app.services.video import generate_ass_subtitles, render_vertical_clip

        clip_dir = (
            os.path.dirname(clip.video_path)
            if clip.video_path and is_path_within(clip.video_path, Config.STORAGE_RESULTS)
            else os.path.join(Config.STORAGE_RESULTS, project.id, f"clip_{clip.clip_index}")
        )
        os.makedirs(clip_dir, exist_ok=True)
        sub_path = os.path.join(clip_dir, "subtitle.ass")
        out_video = os.path.join(clip_dir, "video.mp4")

        if words_in_range:
            generate_ass_subtitles(words_in_range, start_t, sub_path)
        else:
            sub_path = None

        render_res = render_vertical_clip(
            video_path=project.video_path,
            start_time=start_t,
            end_time=end_t,
            output_path=out_video,
            subtitle_ass_path=sub_path,
            force_mode=layout_mode
        )

        clip.start_time = round(start_t, 2)
        clip.end_time = round(end_t, 2)
        clip.duration = round(end_t - start_t, 2)
        clip.layout_mode = render_res.get("layout_mode", layout_mode)
        clip.video_path = render_res.get("output_path", out_video)
        clip.subtitle_path = sub_path or ""
        db.session.commit()

        return jsonify({"success": True, "clip": clip.to_dict()})
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Input angka start/end tidak valid."}), 400
    except Exception as e:
        logger.exception(f"Rerender error for clip {clip_id}: {e}")
        return jsonify({"success": False, "error": "Gagal melakukan re-render klip."}), 500


@web_bp.route("/api/clips/<int:clip_id>", methods=["DELETE"])
@login_required
def delete_clip(clip_id):
    user = get_current_user()
    clip, project = _get_owned_clip(clip_id, user)
    if not clip or not project:
        return jsonify({"success": False, "error": "Klip tidak ditemukan."}), 404

    deleted_paths = []
    if clip.video_path and is_path_within(clip.video_path, Config.STORAGE_RESULTS):
        clip_dir = os.path.dirname(clip.video_path)
        if os.path.isdir(clip_dir) and is_path_within(clip_dir, Config.STORAGE_RESULTS):
            shutil.rmtree(clip_dir, ignore_errors=True)
            deleted_paths.append(clip_dir)

    safe_folder = _safe_folder_name(project)
    for c_dir in (
        os.path.join(Config.STORAGE_RESULTS, safe_folder, f"clip_{clip.clip_index}"),
        os.path.join(Config.STORAGE_RESULTS, project.id, f"clip_{clip.clip_index}"),
    ):
        if c_dir not in deleted_paths and os.path.isdir(c_dir) and is_path_within(c_dir, Config.STORAGE_RESULTS):
            shutil.rmtree(c_dir, ignore_errors=True)

    idx = clip.clip_index
    db.session.delete(clip)
    db.session.commit()
    return jsonify({"success": True, "message": f"Klip #{idx} beserta file storage berhasil dihapus."})


@web_bp.route("/api/projects/<project_id>", methods=["DELETE"])
@login_required
def delete_project(project_id):
    user = get_current_user()
    project = _get_owned_project(project_id, user)
    if not project:
        return jsonify({"success": False, "error": "Proyek tidak ditemukan."}), 404

    safe_folder = _safe_folder_name(project)
    for p_dir in (
        os.path.join(Config.STORAGE_RESULTS, safe_folder),
        os.path.join(Config.STORAGE_RESULTS, project.id),
    ):
        if os.path.isdir(p_dir) and is_path_within(p_dir, Config.STORAGE_RESULTS):
            shutil.rmtree(p_dir, ignore_errors=True)

    for c in project.clips:
        if c.video_path and is_path_within(c.video_path, Config.STORAGE_RESULTS):
            c_dir = os.path.dirname(c.video_path)
            if os.path.isdir(c_dir) and is_path_within(c_dir, Config.STORAGE_RESULTS):
                shutil.rmtree(c_dir, ignore_errors=True)

    if project.video_path and is_path_within(project.video_path, Config.STORAGE_TEMP) and os.path.exists(project.video_path):
        try:
            os.remove(project.video_path)
        except Exception:
            pass

    if os.path.isdir(Config.STORAGE_TEMP):
        for fname in os.listdir(Config.STORAGE_TEMP):
            if fname.startswith(f"{project.id}_"):
                fpath = os.path.join(Config.STORAGE_TEMP, fname)
                if is_path_within(fpath, Config.STORAGE_TEMP):
                    try:
                        if os.path.isfile(fpath):
                            os.remove(fpath)
                        elif os.path.isdir(fpath):
                            shutil.rmtree(fpath, ignore_errors=True)
                    except Exception:
                        pass

    title = project.title
    db.session.delete(project)
    db.session.commit()
    return jsonify({"success": True, "message": f"Project '{title}' beserta semua file storage berhasil dihapus."})


@web_bp.route("/api/projects/<project_id>/export")
@login_required
def export_package(project_id):
    user = get_current_user()
    project = _get_owned_project(project_id, user)
    if not project:
        return "Proyek tidak ditemukan", 404
    clips = Clip.query.filter_by(project_id=project.id).order_by(Clip.clip_index.asc()).all()

    memory_file = io.BytesIO()
    with zipfile.ZipFile(memory_file, "w", zipfile.ZIP_DEFLATED) as zf:
        for c in clips:
            if c.video_path and is_path_within(c.video_path, Config.STORAGE_RESULTS) and os.path.isfile(c.video_path):
                clip_folder = os.path.dirname(c.video_path)
                arc_prefix = f"clip_{c.clip_index}"
                zf.write(c.video_path, arcname=f"{arc_prefix}/video.mp4")
                if c.subtitle_path and is_path_within(c.subtitle_path, Config.STORAGE_RESULTS) and os.path.isfile(c.subtitle_path):
                    zf.write(c.subtitle_path, arcname=f"{arc_prefix}/subtitle.ass")
                clip_txt = os.path.join(clip_folder, "transcript.txt")
                if is_path_within(clip_txt, Config.STORAGE_RESULTS) and os.path.isfile(clip_txt):
                    zf.write(clip_txt, arcname=f"{arc_prefix}/transcript.txt")
                clip_meta = os.path.join(clip_folder, "metadata.json")
                if is_path_within(clip_meta, Config.STORAGE_RESULTS) and os.path.isfile(clip_meta):
                    zf.write(clip_meta, arcname=f"{arc_prefix}/metadata.json")

        if project.transcript:
            zf.writestr("full_transcript.txt", project.transcript.full_text)

    memory_file.seek(0)
    safe_title = secure_filename(_safe_folder_name(project)) or "clips"
    return send_file(
        memory_file,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"{safe_title}_export.zip"
    )
