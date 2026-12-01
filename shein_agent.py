#!/usr/bin/env python3
"""
SHEIN clean-image mail agent
----------------------------
Polls a mailbox for messages that contain a SHEIN product link, downloads the
product photos, cuts out ONLY the garment (face, hair, arms, legs and background
are removed) and replies with the clean images as attachments.

Modes:
    python shein_agent.py                 -> run the mail loop (server mode)
    python shein_agent.py --once          -> check mail one time and exit (GitHub Actions)
    python shein_agent.py --test URL      -> process one link, save to ./out
    python shein_agent.py --image FILE    -> process one local image, save to ./out
"""

import argparse
import email
import imaplib
import io
import json
import logging
import os
import re
import smtplib
import sys
import time
from urllib.parse import urlparse
from email.header import decode_header, make_header
from email.message import EmailMessage
from email.utils import parseaddr

import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image, ImageFilter

load_dotenv()

# ---------------------------------------------------------------- settings
IMAP_HOST = os.getenv("IMAP_HOST", "imap.gmail.com")
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "465"))
EMAIL_USER = os.getenv("EMAIL_USER", "")
EMAIL_PASS = os.getenv("EMAIL_PASS", "")
def _clean_addr(a: str) -> str:
    """Normalize an address: no spaces, quotes or <>, lower case."""
    return (a or "").strip().strip("\"'<>").strip().lower()


# Addresses may be separated by commas, semicolons, spaces or new lines
_SENDER_LIST = [
    c for c in (_clean_addr(x) for x in re.split(r"[,;\s]+", os.getenv("ALLOWED_SENDERS", ""))) if c
]
ALLOWED_SENDERS = set(_SENDER_LIST)
# where results go when the run is started by the one-click bookmarklet
_REAL = [x for x in _SENDER_LIST if x != "*"]
RECIPIENT = os.getenv("RECIPIENT") or (_REAL[0] if _REAL else "")
ALLOW_ALL = "*" in ALLOWED_SENDERS   # ALLOWED_SENDERS=* accepts everyone


def is_allowed(addr: str) -> bool:
    return ALLOW_ALL or _clean_addr(addr) in ALLOWED_SENDERS
# false = send the original photos as they are (faster, no AI model needed)
CUT_GARMENT = os.getenv("CUT_GARMENT", "true").strip().lower() not in ("0", "false", "no")
POLL_SECONDS = int(os.getenv("POLL_SECONDS", "60"))
MAX_IMAGES = int(os.getenv("MAX_IMAGES", "8"))       # images per product
MAX_LINKS = int(os.getenv("MAX_LINKS", "3"))         # products per email
MAX_SIDE = int(os.getenv("MAX_SIDE", "1200"))        # resize before processing
ERODE_PX = int(os.getenv("ERODE_PX", "3"))           # shrink garment mask edges
# Below this share of "person" pixels the image is treated as garment-only
PERSON_THRESHOLD = float(os.getenv("PERSON_THRESHOLD", "0.003"))
PROXY = os.getenv("PROXY") or None

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)

# Labels of the segformer_b2_clothes model
MODEL_ID = "mattmdjaga/segformer_b2_clothes"
CLOTHING_LABELS = {1, 4, 5, 6, 7, 8, 9, 10, 16, 17}  # hat, upper, skirt, pants, dress, belt, shoes, bag, scarf
PERSON_LABELS = {2, 11, 12, 13, 14, 15}              # hair, face, legs, arms

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("shein-agent")


# ---------------------------------------------------------------- segmentation
class Segmenter:
    def __init__(self):
        import torch
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

        log.info("Loading segmentation model (first run downloads ~100MB)...")
        self.torch = torch
        self.proc = SegformerImageProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_ID).eval()

    def labels(self, img: Image.Image) -> np.ndarray:
        torch = self.torch
        inputs = self.proc(images=img, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**inputs).logits
        up = torch.nn.functional.interpolate(
            logits, size=img.size[::-1], mode="bilinear", align_corners=False
        )
        return up.argmax(dim=1)[0].cpu().numpy()


def get_segmenter():
    return Segmenter() if CUT_GARMENT else None


def clean_image(img: Image.Image, seg: Segmenter):
    """Return (image or None, note)."""
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    lab = seg.labels(img)
    total = lab.size

    person_ratio = np.isin(lab, list(PERSON_LABELS)).sum() / total
    cloth = np.isin(lab, list(CLOTHING_LABELS))
    cloth_ratio = cloth.sum() / total

    if person_ratio < PERSON_THRESHOLD:
        return img, "garment-only photo (sent as is)"

    if cloth_ratio < 0.02:
        return None, "no garment detected - skipped"

    mask = Image.fromarray((cloth * 255).astype(np.uint8))
    if ERODE_PX > 0:
        mask = mask.filter(ImageFilter.MinFilter(ERODE_PX * 2 + 1))

    white = Image.new("RGB", img.size, (255, 255, 255))
    out = Image.composite(img, white, mask)

    bbox = mask.getbbox()
    if bbox:
        pad = 20
        l, t, r, b = bbox
        out = out.crop((max(0, l - pad), max(0, t - pad),
                        min(img.width, r + pad), min(img.height, b + pad)))
    return out, "garment cut out"


# ---------------------------------------------------------------- SHEIN fetching
LINK_RE = re.compile(r"https?://[^\s<>\"']*shein[^\s<>\"']*", re.I)
IMG_URL_RE = re.compile(
    r"https?://[^\s<>\"']*(?:ltwebstatic|shein)[^\s<>\"']*?\.(?:jpe?g|png|webp)", re.I
)
GOODS_ID_RE = re.compile(r"-p-(\d+)", re.I)
SIZE_SUFFIX_RE = re.compile(r"(_thumbnail)?_\d+x\d*(?=\.(?:jpg|jpeg|png|webp)$)", re.I)
ALT_HOSTS = ["us.shein.com", "www.shein.com"]   # tried if the original link fails
MIN_SIDE = 300                                     # smaller images are icons/logos


class ProductNotFound(Exception):
    pass


def goods_id(url):
    m = GOODS_ID_RE.search(url or "")
    return m.group(1) if m else None


def normalize(u):
    u = u.strip().split("?")[0]
    if u.startswith("//"):
        u = "https:" + u
    return SIZE_SUFFIX_RE.sub("", u)


def gallery_images(page):
    """Collect images ONLY from places that describe this product:
    structured product data, og:image and the product gallery."""
    urls = []

    def add(u):
        if not isinstance(u, str):
            return
        for part in re.split(r"[\s,]+", u):          # handles srcset too
            if part.startswith(("http", "//")) and re.search(r"\.(jpe?g|png|webp)", part, re.I):
                n = normalize(part)
                if n not in urls:
                    urls.append(n)

    for txt in page.eval_on_selector_all(
        'script[type="application/ld+json"]', "els => els.map(e => e.textContent)"
    ):
        try:
            data = json.loads(txt)
        except Exception:
            continue
        for d in data if isinstance(data, list) else [data]:
            if isinstance(d, dict) and d.get("@type") == "Product":
                imgs = d.get("image") or []
                for i in imgs if isinstance(imgs, list) else [imgs]:
                    add(i.get("url") if isinstance(i, dict) else i)

    for u in page.eval_on_selector_all('meta[property="og:image"]', "els => els.map(e => e.content)"):
        add(u)

    for u in page.eval_on_selector_all(
        '[class*="product-intro"] img',
        "els => els.map(e => e.currentSrc || e.src || e.getAttribute('data-src') || '')",
    ):
        add(u)
    return urls


def fetch_product(url: str):
    """Open the product page in a headless browser and return (title, image_urls).
    Raises ProductNotFound if SHEIN does not show the product page."""
    from playwright.sync_api import sync_playwright

    gid = goods_id(url)
    queue, seen = [url], set()
    with sync_playwright() as p:
        launch = {"headless": True}
        if PROXY:
            launch["proxy"] = {"server": PROXY}
        browser = p.chromium.launch(**launch)
        ctx = browser.new_context(user_agent=UA, locale="en-US",
                                  viewport={"width": 1280, "height": 900})
        ctx.add_init_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        page = ctx.new_page()
        try:
            while queue:
                u = queue.pop(0)
                if u in seen:
                    continue
                seen.add(u)
                try:
                    page.goto(u, wait_until="domcontentloaded", timeout=60000)
                    page.wait_for_timeout(6000)
                except Exception as e:
                    log.warning("Could not open %s: %s", u, e.__class__.__name__)
                    continue

                final, title = page.url, page.title()
                gid = gid or goods_id(final)
                log.info("Opened %s -> %s | title: %s", u, final, title)

                if gid and f"p-{gid}" in urlparse(final).path:
                    imgs = gallery_images(page)
                    log.info("Product images found: %d", len(imgs))
                    if imgs:
                        return title, imgs[:MAX_IMAGES]
                else:
                    log.info("Not a product page (redirected or blocked)")

                if gid:
                    queue += [f"https://{h}/item-p-{gid}.html" for h in ALT_HOSTS]
        finally:
            browser.close()
    raise ProductNotFound()


def download(url: str) -> Image.Image:
    r = requests.get(url, headers={"User-Agent": UA, "Referer": "https://www.shein.com/"},
                     proxies={"https": PROXY, "http": PROXY} if PROXY else None, timeout=30)
    r.raise_for_status()
    return Image.open(io.BytesIO(r.content))


def to_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def product_link(text: str) -> str:
    links = [l for l in LINK_RE.findall(text) if not IMG_URL_RE.fullmatch(l)]
    return links[0] if links else ""


def product_name(url: str) -> str:
    last = urlparse(url).path.rsplit("/", 1)[-1]
    name = re.sub(r"-p-\d+.*$", "", last).replace("-", " ").strip()
    return name[:90] or "SHEIN"


def product_header(link: str) -> str:
    return f"Product: {product_name(link)}\n{link}\n\n" if link else ""


def process_link(url: str, seg: Segmenter):
    """Return (title, [(filename, jpeg_bytes)], notes)."""
    title, urls = fetch_product(url)
    files, notes = process_images(urls, seg)
    return title, files, notes


def process_images(urls, seg: Segmenter):
    """Download, clean and return ([(filename, jpeg_bytes)], notes)."""
    files, notes = [], []
    for i, u in enumerate(urls, 1):
        try:
            img = download(u)
            if min(img.size) < MIN_SIDE:
                notes.append(f"Image {i}: too small, skipped")
                continue
            if seg is None:
                out, note = img.convert("RGB"), "original photo"
                out.thumbnail((MAX_SIDE, MAX_SIDE))
            else:
                out, note = clean_image(img, seg)
            notes.append(f"Image {i}: {note}")
            if out is not None:
                files.append((f"item_{i}.jpg", to_jpeg(out)))
        except Exception as e:
            log.warning("Image %d failed: %s", i, e)
            notes.append(f"Image {i}: failed ({e.__class__.__name__})")
    return files, notes


# ---------------------------------------------------------------- email
def message_text(msg) -> str:
    parts = []
    for part in msg.walk():
        if part.get_content_type() in ("text/plain", "text/html"):
            payload = part.get_payload(decode=True)
            if payload:
                parts.append(payload.decode(part.get_content_charset() or "utf-8", "ignore"))
    return "\n".join(parts)


def send_reply(to: str, subject: str, body: str, files, prefix: str = "Re: "):
    msg = EmailMessage()
    msg["From"] = EMAIL_USER
    msg["To"] = to
    msg["Subject"] = prefix + (subject or "SHEIN")
    msg.set_content(body)
    for name, data in files:
        msg.add_attachment(data, maintype="image", subtype="jpeg", filename=name)
    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT) as s:
        s.login(EMAIL_USER, EMAIL_PASS)
        s.send_message(msg)


def handle_message(msg, sender: str, seg: Segmenter):
    subject = str(make_header(decode_header(msg.get("Subject", ""))))
    text = message_text(msg)

    # Preferred route: image addresses copied with the bookmarklet
    img_urls = list(dict.fromkeys(normalize(u) for u in IMG_URL_RE.findall(text)))[:MAX_IMAGES]
    if img_urls:
        files, notes = process_images(img_urls, seg)
        body = product_header(product_link(text)) + ("\n".join(notes) or "No images were produced.")
        send_reply(sender, subject, body, files)
        log.info("Replied with %d images (from image list)", len(files))
        return

    links = [l for l in dict.fromkeys(LINK_RE.findall(text))
             if not IMG_URL_RE.fullmatch(l)][:MAX_LINKS]
    if not links:
        send_reply(sender, subject, "No SHEIN link or image addresses were found in your message.", [])
        return

    all_files, lines = [], []
    for n, link in enumerate(links, 1):
        try:
            title, files, notes = process_link(link, seg)
            all_files += [(f"p{n}_{name}", data) for name, data in files]
            lines += [f"Product {n}: {title}", link, *notes, ""]
        except ProductNotFound:
            lines += [f"Product {n}: SHEIN did not show the product page to the agent "
                      "(it asked for a CAPTCHA). Use the bookmarklet on the product page "
                      "and send the copied text instead.", link, ""]
        except Exception as e:
            log.exception("Link %d failed", n)
            lines += [f"Product {n}: could not load the page ({e.__class__.__name__})", link, ""]

    if not all_files:
        lines.append("No images could be produced. The site may have blocked the request - try again later.")
    send_reply(sender, subject, "\n".join(lines), all_files)
    log.info("Replied with %d images", len(all_files))


def poll_once(seg: Segmenter):
    with imaplib.IMAP4_SSL(IMAP_HOST) as M:
        M.login(EMAIL_USER, EMAIL_PASS)
        M.select("INBOX")
        _, data = M.search(None, "UNSEEN")
        for num in data[0].split():
            _, msg_data = M.fetch(num, "(RFC822)")  # also marks the message as read
            msg = email.message_from_bytes(msg_data[0][1])
            sender = parseaddr(msg.get("From", ""))[1].lower()
            if not is_allowed(sender):
                log.info("Ignoring mail from a non-allowed sender")
                continue
            try:
                handle_message(msg, sender, seg)
            except Exception:
                log.exception("Failed handling a message")


def check_config():
    if not (EMAIL_USER and EMAIL_PASS and ALLOWED_SENDERS):
        sys.exit("Missing EMAIL_USER / EMAIL_PASS / ALLOWED_SENDERS")


def run_urls(text: str, to: str = ""):
    """Process image addresses sent directly by the one-click bookmarklet."""
    check_config()
    to = (to or "").strip() or RECIPIENT
    if not to or not is_allowed(to):
        sys.exit(f"Recipient is missing or not in ALLOWED_SENDERS "
                 f"(the secret holds {len(_SENDER_LIST)} address(es); recipient given: {'yes' if to else 'no'})")
    urls = list(dict.fromkeys(normalize(u) for u in IMG_URL_RE.findall(text)))[:MAX_IMAGES]
    if not urls:
        sys.exit("No image addresses received")
    files, notes = process_images(urls, get_segmenter())
    link = product_link(text)
    body = product_header(link) + ("\n".join(notes) or "No images were produced.")
    send_reply(to, product_name(link) if link else "SHEIN", body, files, prefix="SHEIN: ")
    log.info("Sent %d images", len(files))


def run_loop():
    check_config()
    seg = get_segmenter()
    log.info("Agent running. Checking mail every %ds", POLL_SECONDS)
    while True:
        try:
            poll_once(seg)
        except Exception:
            log.exception("Polling error")
        time.sleep(POLL_SECONDS)


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", metavar="TEXT", help="image addresses (one-click mode)")
    ap.add_argument("--to", default="", help="recipient for --urls (must be allowed)")
    ap.add_argument("--once", action="store_true", help="check mail one time and exit")
    ap.add_argument("--test", metavar="URL", help="process one SHEIN link and save to ./out")
    ap.add_argument("--image", metavar="FILE", help="process one local image and save to ./out")
    args = ap.parse_args()

    if args.urls:
        run_urls(args.urls, args.to)
    elif args.once:
        check_config()
        poll_once(get_segmenter())
    elif args.test or args.image:
        os.makedirs("out", exist_ok=True)
        seg = get_segmenter()
        if args.image:
            out, note = clean_image(Image.open(args.image), seg)
            print(note)
            if out is not None:
                out.save("out/result.jpg")
        else:
            title, files, notes = process_link(args.test, seg)
            print(title, *notes, sep="\n")
            for name, data in files:
                with open(os.path.join("out", name), "wb") as f:
                    f.write(data)
        print("Saved to ./out")
    else:
        run_loop()


if __name__ == "__main__":
    main()
