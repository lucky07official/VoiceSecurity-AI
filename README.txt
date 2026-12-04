VOICEGUARD AI — UPDATED AUTHENTICATION UI

The login screen now opens with a centered VoiceGuard shield brand mark and a clean,
mobile-app-inspired authentication layout with three clear tabs:
- Log in
- Create account
- Forgot password

Existing Gmail OTP verification, password reset, database, user dashboard, analysis
features and admin portal are retained.

Run locally:
1. Install Python 3.10–3.12.
2. Open this folder in CMD.
3. python -m venv .venv
4. .venv\\Scripts\\activate
5. pip install -r requirements.txt
6. Configure Gmail SMTP and OTP_SECRET in .env / Streamlit Secrets.
7. streamlit run app.py

For Streamlit Cloud, upload app.py and requirements.txt and configure secrets in
App settings → Secrets. Do not upload .env or credentials to GitHub.
