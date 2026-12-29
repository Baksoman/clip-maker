import os
import secrets
from flask import Flask, request, session
from werkzeug.middleware.proxy_fix import ProxyFix
from app.config import Config
from app.db import db

def create_app(config_class=Config):
    app = Flask(
        __name__,
        template_folder="web/templates",
        static_folder="web/static"
    )
    app.config.from_object(config_class)

    # Ensure storage paths exist
    os.makedirs(app.config["STORAGE_RESULTS"], exist_ok=True)
    os.makedirs(app.config["STORAGE_TEMP"], exist_ok=True)

    # Initialize extensions
    db.init_app(app)

    # Enable WAL mode for SQLite to support concurrent worker & web reads
    with app.app_context():
        if "sqlite" in app.config["SQLALCHEMY_DATABASE_URI"]:
            with db.engine.connect() as conn:
                from sqlalchemy import text
                conn.execute(text("PRAGMA journal_mode=WAL;"))
        db.create_all()
        if "sqlite" in app.config["SQLALCHEMY_DATABASE_URI"]:
            with db.engine.connect() as conn:
                from sqlalchemy import text
                proj_cols = [r[1] for r in conn.execute(text("PRAGMA table_info(projects);")).fetchall()]
                if "user_id" not in proj_cols:
                    conn.execute(text("ALTER TABLE projects ADD COLUMN user_id VARCHAR(36);"))
                job_cols = [r[1] for r in conn.execute(text("PRAGMA table_info(jobs);")).fetchall()]
                if "status_detail" not in job_cols:
                    conn.execute(text("ALTER TABLE jobs ADD COLUMN status_detail TEXT;"))
                clip_cols = [r[1] for r in conn.execute(text("PRAGMA table_info(clips);")).fetchall()]
                if "clip_status" not in clip_cols:
                    conn.execute(text("ALTER TABLE clips ADD COLUMN clip_status TEXT DEFAULT 'PENDING';"))
                if "layout_mode" not in clip_cols:
                    conn.execute(text("ALTER TABLE clips ADD COLUMN layout_mode VARCHAR(32) DEFAULT 'AUTO';"))
                conn.commit()

    # Support reverse proxies like JupyterHub / jupyter-server-proxy
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        return response

    # Context processor to inject base_path, current_user, and csrf_token into all templates
    @app.context_processor
    def inject_globals():
        base_path = request.environ.get("HTTP_X_FORWARDED_PREFIX", "").rstrip("/")
        if not base_path and app.config.get("APPLICATION_ROOT"):
            cfg_root = app.config["APPLICATION_ROOT"].rstrip("/")
            if cfg_root:
                base_path = cfg_root
        if not base_path and request.script_root:
            base_path = request.script_root.rstrip("/")

        if "csrf_token" not in session:
            session["csrf_token"] = secrets.token_urlsafe(32)

        from app.models import User
        uid = session.get("user_id")
        current_user = db.session.get(User, uid) if uid else None
        if uid and not current_user:
            session.pop("user_id", None)

        return {
            "base_path": base_path,
            "url_prefix": base_path,
            "csrf_token": session["csrf_token"],
            "current_user": current_user,
            "google_oauth_enabled": bool(app.config.get("GOOGLE_CLIENT_ID") and app.config.get("GOOGLE_CLIENT_SECRET")),
        }

    # Register web blueprint
    from app.web.routes import web_bp
    app.register_blueprint(web_bp)

    return app
