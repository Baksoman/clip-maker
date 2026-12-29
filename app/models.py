from datetime import datetime, timezone
import uuid
import json
import copy
from werkzeug.security import generate_password_hash, check_password_hash
from app.db import db

def generate_uuid():
    return str(uuid.uuid4())

DEFAULT_CRITIC_CONFIG = {
    "step1": {
        "enabled": True,
        "criteria_label": "Highlight & Transkrip (LLM Quality Check)",
        "min_score": 6.0,
        "duration_tolerance": 5.0,
        "system_prompt": (
            "You are a strict viral video quality reviewer. "
            "Assess whether this video segment works as a standalone short clip. "
            "Evaluate on two criteria: 1) Hook strength (1-5), 2) Context completeness (1-5). "
            "Respond ONLY with a JSON object."
        ),
        "user_prompt_template": (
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
        ),
    },
    "step2": {
        "enabled": True,
        "criteria_label": "Validasi File Video 9:16 (Ukuran & Integritas Render)",
        "min_file_size_bytes": 50000,
    },
    "step3": {
        "enabled": True,
        "criteria_label": "Sinkronisasi Subtitle & Audio (Word-Level Timing)",
        "require_words": True,
        "max_leading_silence": 10.0,
    },
}

def _clamp_float(val, default, lo, hi):
    try:
        v = float(val)
        if v != v:  # NaN
            return default
        return max(lo, min(hi, round(v, 2)))
    except Exception:
        return default

def _clamp_int(val, default, lo, hi):
    try:
        return max(lo, min(hi, int(val)))
    except Exception:
        return default

def sanitize_critic_config(raw: dict) -> dict:
    """Validate and normalize user-supplied 3-step critic config."""
    cfg = copy.deepcopy(DEFAULT_CRITIC_CONFIG)
    if not isinstance(raw, dict):
        return cfg

    s1 = raw.get("step1") if isinstance(raw.get("step1"), dict) else {}
    cfg["step1"]["enabled"] = bool(s1.get("enabled", True))
    label1 = str(s1.get("criteria_label", cfg["step1"]["criteria_label"])).strip()[:160]
    cfg["step1"]["criteria_label"] = label1 or DEFAULT_CRITIC_CONFIG["step1"]["criteria_label"]
    cfg["step1"]["min_score"] = _clamp_float(s1.get("min_score", 6.0), 6.0, 1.0, 10.0)
    cfg["step1"]["duration_tolerance"] = _clamp_float(s1.get("duration_tolerance", 5.0), 5.0, 0.0, 30.0)
    sys_p = str(s1.get("system_prompt", cfg["step1"]["system_prompt"])).strip()[:2000]
    cfg["step1"]["system_prompt"] = sys_p or DEFAULT_CRITIC_CONFIG["step1"]["system_prompt"]
    usr_p = str(s1.get("user_prompt_template", cfg["step1"]["user_prompt_template"])).strip()[:3000]
    cfg["step1"]["user_prompt_template"] = usr_p or DEFAULT_CRITIC_CONFIG["step1"]["user_prompt_template"]

    s2 = raw.get("step2") if isinstance(raw.get("step2"), dict) else {}
    cfg["step2"]["enabled"] = bool(s2.get("enabled", True))
    label2 = str(s2.get("criteria_label", cfg["step2"]["criteria_label"])).strip()[:160]
    cfg["step2"]["criteria_label"] = label2 or DEFAULT_CRITIC_CONFIG["step2"]["criteria_label"]
    cfg["step2"]["min_file_size_bytes"] = _clamp_int(s2.get("min_file_size_bytes", 50000), 50000, 1000, 50000000)

    s3 = raw.get("step3") if isinstance(raw.get("step3"), dict) else {}
    cfg["step3"]["enabled"] = bool(s3.get("enabled", True))
    label3 = str(s3.get("criteria_label", cfg["step3"]["criteria_label"])).strip()[:160]
    cfg["step3"]["criteria_label"] = label3 or DEFAULT_CRITIC_CONFIG["step3"]["criteria_label"]
    cfg["step3"]["require_words"] = bool(s3.get("require_words", True))
    cfg["step3"]["max_leading_silence"] = _clamp_float(s3.get("max_leading_silence", 10.0), 10.0, 0.0, 60.0)

    return cfg

class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.String(36), primary_key=True, default=generate_uuid)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    name = db.Column(db.String(120), nullable=False)
    password_hash = db.Column(db.String(255), nullable=True)
    google_id = db.Column(db.String(128), unique=True, nullable=True)
    avatar_url = db.Column(db.String(512), nullable=True)
    critic_config_json = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    projects = db.relationship("Project", backref="owner", lazy=True)

    def set_password(self, password: str):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password: str) -> bool:
        if not self.password_hash or not password:
            return False
        return check_password_hash(self.password_hash, password)

    def get_critic_config(self) -> dict:
        if self.critic_config_json:
            try:
                parsed = json.loads(self.critic_config_json)
                return sanitize_critic_config(parsed)
            except Exception:
                pass
        return copy.deepcopy(DEFAULT_CRITIC_CONFIG)

    def set_critic_config(self, raw_cfg: dict) -> dict:
        clean = sanitize_critic_config(raw_cfg)
        self.critic_config_json = json.dumps(clean, ensure_ascii=False)
        return clean

    def to_public_dict(self):
        return {
            "id": self.id,
            "email": self.email,
            "name": self.name,
            "avatar_url": self.avatar_url,
            "has_google": bool(self.google_id),
        }

class Project(db.Model):
    __tablename__ = "projects"

    id = db.Column(db.String(36), primary_key=True, default=generate_uuid)
    user_id = db.Column(db.String(36), db.ForeignKey("users.id"), nullable=True, index=True)
    title = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    video_path = db.Column(db.String(512), nullable=False)
    duration = db.Column(db.Float, default=0.0)
    status = db.Column(db.String(32), default="QUEUED")  # QUEUED, PROCESSING, COMPLETED, FAILED
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    jobs = db.relationship("Job", backref="project", cascade="all, delete-orphan", lazy=True)
    transcript = db.relationship("Transcript", backref="project", uselist=False, cascade="all, delete-orphan")
    clips = db.relationship("Clip", backref="project", cascade="all, delete-orphan", lazy=True, order_by="Clip.clip_index")

    def to_dict(self):
        return {
            "id": self.id,
            "title": self.title,
            "original_filename": self.original_filename,
            "duration": round(self.duration, 2),
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "clip_count": len(self.clips)
        }

class Job(db.Model):
    __tablename__ = "jobs"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    project_id = db.Column(db.String(36), db.ForeignKey("projects.id"), nullable=False)
    step = db.Column(db.String(64), default="PENDING")
    progress = db.Column(db.Integer, default=0)
    message = db.Column(db.String(255), default="Job queued")
    status_detail = db.Column(db.Text, nullable=True)  # JSON: {transcript, highlights, clips_progress}
    error_log = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    def to_dict(self):
        parsed_detail = {}
        if self.status_detail:
            try:
                parsed_detail = json.loads(self.status_detail)
            except Exception:
                parsed_detail = {"raw": self.status_detail}
        return {
            "id": self.id,
            "project_id": self.project_id,
            "step": self.step,
            "progress": self.progress,
            "message": self.message,
            "status_detail": parsed_detail,
            "error_log": self.error_log,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None
        }

class Transcript(db.Model):
    __tablename__ = "transcripts"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    project_id = db.Column(db.String(36), db.ForeignKey("projects.id"), nullable=False, unique=True)
    language = db.Column(db.String(10), default="en")
    full_text = db.Column(db.Text, nullable=False)
    segments_json = db.Column(db.Text, nullable=False)  # JSON-encoded word/sentence segments
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def get_segments(self):
        try:
            return json.loads(self.segments_json)
        except Exception:
            return []

class Clip(db.Model):
    __tablename__ = "clips"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    project_id = db.Column(db.String(36), db.ForeignKey("projects.id"), nullable=False)
    clip_index = db.Column(db.Integer, default=1)
    start_time = db.Column(db.Float, nullable=False)
    end_time = db.Column(db.Float, nullable=False)
    duration = db.Column(db.Float, nullable=False)
    summary = db.Column(db.Text, nullable=True)
    hook_reason = db.Column(db.Text, nullable=True)
    
    # Critic evaluation
    critic_score = db.Column(db.Float, default=0.0)
    critic_feedback = db.Column(db.Text, nullable=True)  # JSON formatted feedback
    revision_count = db.Column(db.Integer, default=0)
    is_approved = db.Column(db.Boolean, default=False)
    clip_status = db.Column(db.String(32), default="PENDING")  # PENDING, EDITING, CRITIQUING, APPROVED, REJECTED

    # Generated files & metadata
    layout_mode = db.Column(db.String(32), default="AUTO")
    video_path = db.Column(db.String(512), nullable=True)
    subtitle_path = db.Column(db.String(512), nullable=True)
    title = db.Column(db.String(255), nullable=True)
    caption = db.Column(db.Text, nullable=True)
    hashtags = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self):
        return {
            "id": self.id,
            "project_id": self.project_id,
            "clip_index": self.clip_index,
            "start_time": round(self.start_time, 2),
            "end_time": round(self.end_time, 2),
            "duration": round(self.duration, 2),
            "summary": self.summary,
            "hook_reason": self.hook_reason,
            "critic_score": self.critic_score,
            "is_approved": self.is_approved,
            "revision_count": self.revision_count,
            "title": self.title,
            "caption": self.caption,
            "hashtags": self.hashtags,
            "layout_mode": self.layout_mode or "AUTO",
            "video_url": f"/api/clips/{self.id}/video" if self.video_path else None
        }
