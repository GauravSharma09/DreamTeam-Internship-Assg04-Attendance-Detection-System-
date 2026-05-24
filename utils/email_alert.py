import smtplib
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

SENDER_EMAIL   = os.getenv("EMAIL_ADDRESS", "")
SENDER_PASSWORD = os.getenv("EMAIL_PASSWORD", "")
RECEIVER_EMAIL = os.getenv("NOTIFY_EMAIL", "")


def send_attendance_email(student_name: str, timestamp: str):
    if not SENDER_EMAIL or not SENDER_PASSWORD:
        print("Email credentials not set in .env")
        return False

    subject = f"Attendance Marked — {student_name}"
    body = f"""
    <html><body>
    <h2>Attendance Alert</h2>
    <p><b>Student:</b> {student_name}</p>
    <p><b>Date:</b> {datetime.now().strftime('%A, %d %B %Y')}</p>
    <p><b>Time:</b> {timestamp}</p>
    <p><i>Smart Attendance System — Batch E2 (TFS)</i></p>
    </body></html>
    """

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = SENDER_EMAIL
    msg["To"]      = RECEIVER_EMAIL
    msg.attach(MIMEText(body, "html"))

    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.ehlo()
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())
        print(f"Email sent for {student_name}")
        return True
    except Exception as e:
        print(f"Email failed: {e}")
        return False