# AI Review Detector

Flask web app that scores product reviews with a TF-IDF + Logistic Regression model.

## Setup
    python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env                                  # fill in SECRET_KEY / SERPAPI_KEY
    python train_model.py --data reviews.csv --text-col text --label-col label
    python app.py                                         # http://127.0.0.1:5000

`python train_model.py --demo` only creates a tiny placeholder model for testing the UI.
Production: `gunicorn app:app` with environment variables set.

## Structure
app.py (routes/auth) · services.py (fetching + ML) · train_model.py · templates/ · static/

## Pages
`/` Home · `/detect` Fake Review Detector · `/image` Image Detector · `/sentiment` · `/explain` Explainable AI ·
`/about` · `/help` · `/admin` (admins only).

## Admin access
Set `ADMIN_EMAIL=you@example.com` before signing up with that email, or promote an existing user:
`flask --app app make-admin you@example.com`

## MySQL (optional)
    CREATE DATABASE review_detector CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
Then set `DATABASE_URL=mysql://user:password@localhost:3306/review_detector` in `.env`. Tables are created on startup.
Make an admin: set `ADMIN_EMAIL` before signing up, or run `flask --app app make-admin you@example.com`.
