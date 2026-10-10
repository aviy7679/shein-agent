#!/usr/bin/env python3
"""Light check (standard library only): is there unread mail from an allowed sender?
Does not mark anything as read. Writes has_mail=true/false for GitHub Actions."""
import imaplib
import os

user = os.environ["EMAIL_USER"]
password = os.environ["EMAIL_PASS"]
senders = [s.strip() for s in os.environ["ALLOWED_SENDERS"].split(",") if s.strip()]

has_mail = False
with imaplib.IMAP4_SSL(os.getenv("IMAP_HOST", "imap.gmail.com")) as M:
    M.login(user, password)
    M.select("INBOX", readonly=True)
    if "*" in senders:                      # accept mail from anyone
        _, data = M.search(None, "UNSEEN")
        has_mail = bool(data[0].split())
    else:
        for s in senders:
            _, data = M.search(None, "UNSEEN", "FROM", f'"{s}"')
            if data[0].split():
                has_mail = True
                break

line = f"has_mail={'true' if has_mail else 'false'}"
print(line)
out = os.environ.get("GITHUB_OUTPUT")
if out:
    with open(out, "a") as f:
        f.write(line + "\n")
