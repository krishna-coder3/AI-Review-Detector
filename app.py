"""AI Review Detector - Flask application (routes, auth, admin, configuration)."""
import json
import logging
import os
import re
import secrets
from functools import wraps
from pathlib import Path

import click
from flask import (Flask, abort, flash, g, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

import db as dbm
import image_forensics
import services

BASE_DIR = Path(__file__).resolve().parent
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-only-change-me")
    SERPAPI_KEY = os.environ.get("SERPAPI_KEY", "")
    ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "").strip().lower()   # this email becomes admin on signup
    DEMO_MODE = os.environ.get("DEMO_MODE", "0") == "1"
    DATABASE_URL = os.environ.get("DATABASE_URL", "")      # mysql://user:pass@host/dbname (empty = SQLite)
    DB_PATH = os.environ.get("DB_PATH", str(BASE_DIR / "users.db"))
    MODEL_PATH = str(BASE_DIR / os.environ.get("MODEL_PATH", "model.pkl"))
    VECTORIZER_PATH = str(BASE_DIR / os.environ.get("VECTORIZER_PATH", "vectorizer.pkl"))
    METRICS_PATH = str(BASE_DIR / "metrics.json")
    MAX_CONTENT_LENGTH = 8 * 1024 * 1024          # 8 MB uploads
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"


app = Flask(__name__)
app.config.from_object(Config)
if app.config["SECRET_KEY"] == "dev-only-change-me":
    app.logger.warning("Using the default SECRET_KEY - set SECRET_KEY before deploying!")

analyzer = services.ReviewAnalyzer(app.config["MODEL_PATH"], app.config["VECTORIZER_PATH"])
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ---------------- Database ----------------
def get_db():
    if "db" not in g:
        g.db = dbm.connect(app.config["DATABASE_URL"], app.config["DB_PATH"])
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    conn = dbm.connect(app.config["DATABASE_URL"], app.config["DB_PATH"])
    try:
        dbm.init_schema(conn)
    finally:
        conn.close()


def log_event(kind, summary, verdict=None, score=None, result=None):
    """Store one activity row (and the full result JSON when given). Returns the event id."""
    db = get_db()
    cur = db.execute(
        "INSERT INTO events(user_id,email,kind,summary,verdict,score,result_json) VALUES(?,?,?,?,?,?,?)",
        (session.get("user_id"), session.get("email"), kind, summary[:250], verdict, score,
         json.dumps(result) if result is not None else None))
    db.commit()
    return cur.lastrowid


def activity_stats(user_id=None):
    """Chart data for the analytics dashboard (one user, or everyone when user_id is None)."""
    db = get_db()
    where, args = ("WHERE user_id=?", (user_id,)) if user_id else ("", ())
    more = where + " AND " if where else "WHERE "
    kinds = db.execute(f"SELECT kind, COUNT(*) AS n FROM events {where} GROUP BY kind", args).fetchall()
    days = db.execute(f"SELECT DATE(created_at) AS d, COUNT(*) AS n FROM events {where} "
                      "GROUP BY DATE(created_at) ORDER BY d DESC LIMIT 14", args).fetchall()[::-1]
    trust = db.execute(f"SELECT score FROM events {more}kind='review' ORDER BY id DESC LIMIT 20", args).fetchall()[::-1]
    sent = db.execute(f"SELECT verdict, COUNT(*) AS n FROM events {more}kind='sentiment' GROUP BY verdict", args).fetchall()
    return {"kinds": {"labels": [r["kind"] for r in kinds], "values": [r["n"] for r in kinds]},
            "days": {"labels": [str(r["d"]) for r in days], "values": [r["n"] for r in days]},
            "trust": [r["score"] for r in trust],
            "sentiment": {"labels": [r["verdict"] for r in sent], "values": [r["n"] for r in sent]}}


# ---------------- Security helpers ----------------
def csrf_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_hex(16)
    return session["_csrf"]


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def csrf_protect():
    if request.method == "POST":
        token = session.get("_csrf")
        if not token or not secrets.compare_digest(token, request.form.get("_csrf", "")):
            abort(400, "Invalid or missing CSRF token. Reload the page and try again.")


def current_user():
    if "user_id" not in session:
        return None
    if "user" not in g:
        g.user = get_db().execute("SELECT * FROM users WHERE id=?", (session["user_id"],)).fetchone()
    return g.user


@app.context_processor
def inject_user():
    user = current_user()
    return {"is_admin": bool(user and user["is_admin"])}


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user():
            flash("Please log in to continue.", "info")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @wraps(view)
    @login_required
    def wrapped(*args, **kwargs):
        if not current_user()["is_admin"]:
            abort(403)
        return view(*args, **kwargs)
    return wrapped


def collect_reviews(url, pasted):
    """Priority: pasted reviews > live Amazon reviews > demo (only if enabled)."""
    reviews = services.parse_pasted_reviews(pasted)
    if reviews:
        return reviews, "pasted"
    reviews = services.fetch_amazon_reviews(url, app.config["SERPAPI_KEY"]) if url else []
    if reviews:
        return reviews, "amazon"
    if app.config["DEMO_MODE"]:
        return services.demo_reviews(), "demo"
    return [], None


def load_metrics():
    try:
        return json.loads(Path(app.config["METRICS_PATH"]).read_text())
    except (OSError, ValueError):
        return {}


# ---------------- Public pages ----------------
@app.route("/")
def index():
    db = get_db()
    acc = load_metrics().get("test_accuracy")
    stats = {"accuracy": f"{acc * 100:.1f}%" if acc else "-",
             "analyses": db.execute("SELECT COUNT(*) FROM events").fetchone()[0],
             "tools": 4}
    return render_template("index.html", stats=stats)


@app.route("/about")
def about():
    return render_template("about.html", metrics=load_metrics(), sentiment_engine=services.analyze_sentiment("ok")["engine"])


@app.route("/help")
def help_page():
    return render_template("help.html")


# ---------------- Tools ----------------
@app.route("/detect", methods=["GET", "POST"])
def detect():
    result, product_url = None, ""
    if request.method == "POST":
        if not current_user():
            flash("Please log in to analyze reviews.", "info")
            return redirect(url_for("login", next="/detect"))
        product_url = request.form.get("product_url", "").strip()
        if product_url and not re.match(r"^https?://", product_url):
            flash("Product link must start with http:// or https://", "error")
        elif not analyzer.ready:
            flash(analyzer.error or "ML model not loaded. Run train_model.py first.", "error")
        else:
            reviews, source = collect_reviews(product_url, request.form.get("reviews", ""))
            if not reviews:
                flash("Could not fetch reviews for this link. Paste a few reviews below (one per line).", "error")
            else:
                result = analyzer.analyze(reviews, source)
                result["product_url"] = product_url
                eid = log_event("review", product_url or f"{len(reviews)} pasted reviews",
                                result["verdict"], result["score"], result)
                return redirect(url_for("result_page", eid=eid))
    return render_template("detect.html", result=result, product_url=product_url)


@app.route("/image", methods=["GET", "POST"])
def image_detector():
    result = None
    if request.method == "POST":
        if not current_user():
            flash("Please log in to analyze images.", "info")
            return redirect(url_for("login", next="/image"))
        file = request.files.get("image")
        if not file or not file.filename:
            flash("Choose an image first.", "error")
        else:
            db = get_db()
            known = [(r["hash"], r["filename"]) for r in
                     db.execute("SELECT hash, filename FROM image_hashes ORDER BY id DESC LIMIT 5000")]
            try:
                name = os.path.basename(file.filename)[:80]
                result = image_forensics.analyze_image(file.read(), known, name)
                db.execute("INSERT INTO image_hashes(hash, filename, user_id) VALUES(?,?,?)",
                           (result["dhash"], name, session["user_id"]))
                db.commit()
                log_event("image", name, result["verdict"], result["score"],
                          {k: v for k, v in result.items() if k != "ela"})
            except ValueError as exc:
                flash(str(exc), "error")
    return render_template("image.html", result=result)


@app.route("/sentiment", methods=["GET", "POST"])
def sentiment():
    result, text = None, ""
    if request.method == "POST":
        if not current_user():
            flash("Please log in to use sentiment analysis.", "info")
            return redirect(url_for("login", next="/sentiment"))
        text = request.form.get("text", "").strip()[:3000]
        if not text:
            flash("Enter some text to analyze.", "error")
        else:
            result = services.analyze_sentiment(text)
            log_event("sentiment", text, result["label"], round((result["compound"] + 1) * 50))
    return render_template("sentiment.html", result=result, text=text)


@app.route("/explain", methods=["GET", "POST"])
def explain():
    result, exp, text = None, None, ""
    if request.method == "POST":
        if not current_user():
            flash("Please log in to use Explainable AI.", "info")
            return redirect(url_for("login", next="/explain"))
        text = request.form.get("text", "").strip()[:3000]
        if not text:
            flash("Enter a review to explain.", "error")
        elif not analyzer.ready:
            flash(analyzer.error or "ML model not loaded. Run train_model.py first.", "error")
        else:
            result = analyzer.analyze([text], "pasted")
            exp = analyzer.explain(text)
            log_event("explain", text, result["verdict"], result["score"])
    return render_template("explain.html", result=result, exp=exp, text=text)


# ---------------- Result, history, analytics ----------------
KINDS = ("review", "image", "sentiment", "explain")
PAGE_SIZE = 20


@app.route("/result/<int:eid>")
@login_required
def result_page(eid):
    ev = get_db().execute("SELECT * FROM events WHERE id=?", (eid,)).fetchone()
    if not ev or not ev["result_json"] or (ev["user_id"] != session["user_id"] and not current_user()["is_admin"]):
        abort(404)
    result = json.loads(ev["result_json"])
    if ev["kind"] == "image":
        return render_template("image.html", result=result)
    return render_template("result.html", result=result, event=ev)


@app.route("/history")
@login_required
def history():
    kind = request.args.get("kind", "")
    page = max(1, request.args.get("page", 1, type=int))
    where, args = "WHERE user_id=?", [session["user_id"]]
    if kind in KINDS:
        where += " AND kind=?"
        args.append(kind)
    db = get_db()
    total = db.execute(f"SELECT COUNT(*) FROM events {where}", args).fetchone()[0]
    rows = db.execute(
        f"SELECT id, kind, summary, verdict, score, created_at, (result_json IS NOT NULL) AS has_detail "
        f"FROM events {where} ORDER BY id DESC LIMIT ? OFFSET ?", args + [PAGE_SIZE, (page - 1) * PAGE_SIZE]).fetchall()
    return render_template("history.html", rows=rows, kind=kind, kinds=KINDS, page=page,
                           pages=max(1, -(-total // PAGE_SIZE)), total=total)


@app.route("/analytics")
@login_required
def analytics():
    charts = activity_stats(session["user_id"])
    k = dict(zip(charts["kinds"]["labels"], charts["kinds"]["values"]))
    trust = charts["trust"]
    kpis = {"total": sum(k.values()), "reviews": k.get("review", 0), "images": k.get("image", 0),
            "avg_trust": round(sum(trust) / len(trust)) if trust else "-"}
    return render_template("analytics.html", charts=charts, kpis=kpis)


# ---------------- Auth ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        user = get_db().execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if user and check_password_hash(user["password_hash"], request.form.get("password", "")):
            session.clear()
            session["user_id"], session["email"] = user["id"], user["email"]
            nxt = request.args.get("next", "/")
            return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else "/")
        flash("Invalid email or password.", "error")
    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not EMAIL_RE.match(email):
            flash("Enter a valid email address.", "error")
        elif len(password) < 8:
            flash("Password must be at least 8 characters.", "error")
        else:
            try:
                db = get_db()
                admin = int(bool(app.config["ADMIN_EMAIL"]) and email == app.config["ADMIN_EMAIL"])
                db.execute("INSERT INTO users(email, password_hash, is_admin) VALUES(?,?,?)",
                           (email, generate_password_hash(password), admin))
                db.commit()
                flash("Account created. Please log in.", "success")
                return redirect(url_for("login"))
            except dbm.INTEGRITY_ERRORS:
                flash("An account with this email already exists.", "error")
    return render_template("signup.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


# ---------------- Admin panel ----------------
@app.route("/admin")
@admin_required
def admin_dashboard():
    db = get_db()
    q = lambda sql: db.execute(sql).fetchone()[0]
    stats = {"users": q("SELECT COUNT(*) FROM users"), "admins": q("SELECT COUNT(*) FROM users WHERE is_admin=1"),
             "events": q("SELECT COUNT(*) FROM events"), "images": q("SELECT COUNT(*) FROM image_hashes")}
    by_kind = db.execute("SELECT kind, COUNT(*) n FROM events GROUP BY kind ORDER BY n DESC").fetchall()
    recent = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 25").fetchall()
    return render_template("admin/dashboard.html", stats=stats, by_kind=by_kind, recent=recent,
                           model_ready=analyzer.ready, metrics=load_metrics(),
                           charts=activity_stats())


@app.route("/admin/users")
@admin_required
def admin_users():
    users = get_db().execute("SELECT id, email, is_admin, created_at FROM users ORDER BY id").fetchall()
    return render_template("admin/users.html", users=users)


@app.route("/admin/users/<int:uid>/<action>", methods=["POST"])
@admin_required
def admin_user_action(uid, action):
    if uid == session["user_id"]:
        flash("You cannot change your own account here.", "error")
        return redirect(url_for("admin_users"))
    db = get_db()
    if action == "toggle-admin":
        db.execute("UPDATE users SET is_admin = 1 - is_admin WHERE id=?", (uid,))
    elif action == "delete":
        db.execute("DELETE FROM users WHERE id=?", (uid,))
    else:
        abort(404)
    db.commit()
    flash("User updated.", "success")
    return redirect(url_for("admin_users"))


@app.errorhandler(403)
def forbidden(_e):
    return render_template("error.html", code=403, msg="You do not have access to this page."), 403


@app.errorhandler(400)
def bad_request(e):
    return render_template("error.html", code=400, msg=getattr(e, "description", "Bad request.")), 400


@app.errorhandler(413)
def too_large(_e):
    flash("Image is too large (max 8 MB).", "error")
    return redirect(url_for("image_detector"))


@app.errorhandler(404)
def not_found(_e):
    return render_template("error.html", code=404, msg="Page not found."), 404


@app.cli.command("make-admin")
@click.argument("email")
def make_admin(email):
    """Promote an existing user:  flask --app app make-admin you@example.com"""
    db = dbm.connect(app.config["DATABASE_URL"], app.config["DB_PATH"])
    n = db.execute("UPDATE users SET is_admin=1 WHERE email=?", (email.strip().lower(),)).rowcount
    db.commit()
    db.close()
    click.echo("Done." if n else "No user with that email.")


init_db()

if __name__ == "__main__":
    # Local development only. In production run:  gunicorn app:app
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)),
            debug=os.environ.get("FLASK_DEBUG") == "1")
