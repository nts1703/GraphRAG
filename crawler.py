import argparse
import csv
import hashlib
import logging
import re
import time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag, unquote
from urllib.robotparser import RobotFileParser
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
SEEDS = [
    "https://www.thaiwah.com/en/corporate-governance/corporate-policies-documents",
    "https://investor.indexlivingmall.com/en/corporate-governance/corporate-policies-and-document",
    "https://www.dusit-international.com/en/about-dusit/governance/policies-and-guidelines",
    "https://group.dhl.com/en/sustainability/governance.html",
    "https://group.dhl.com/en/about-us/code-of-conduct/supplier-code-of-conduct.html",
    "https://investor.iconplc.com/corporate-governance/governance-documents",
    "https://investor.scgpackaging.com/en/corporate-governance/corporate-governance-policies-and-guidelines",
    "https://www.verizon.com/about/our-company/how-we-lead/policies/supplier-code-of-conduct",
    "https://ir.vincom.com.vn/en/corporate-documents/",
    "https://ir.vincom.com.vn/en/corporate-documents/corporate-governance-regulation/",
    "https://www.scgvietnam.vn/corporate-governance/",
    "https://www.cpgroupglobal.com/en/corporate-governance/group-code-of-conduct-policies-and-guidelines",
    "https://www.thantawan.com/en/governance/policies-and-documents",
    "https://investor.medezegroup.com/en/corporate-governance/corporate-governance-policy",
    "https://investors.arcb.com/governance/governance-documents/default.aspx",
    "https://ir.polaris.com/governance/governance-documents/default.aspx",
    "https://investors.averydennison.com/governance/governance-documents/default.aspx",
    "https://masterbrand.com/investors/governance/governance-documents/default.aspx",
    "https://ir.huntington.com/corporate-governance/governance-documents",
    "https://www.samsung.com/global/ir/governance-csr/global-code-of-conduct/",
    "https://investors.yum.com/governance/governance-documents/",
    "https://www.wpgholdings.com/investors/corporate_governance/en/major-internal-policies",
    "https://ir.datacm.com/policies-guidelines/",
    "https://www.smiths.com/about-us/corporate-governance/our-policies/supplier-code-of-business-ethics",
    "https://www.compass-group.com/en/who-we-are/corporate-governance/policies/scoc.html",
    "https://www.bertelsmann.com/en/company/compliance/business-partners/",
    "https://www.deloitte.com/global/en/about/story/purpose-values/supplier-code-of-conduct.html",
    "https://www.nielsen.com/about-us/responsibility-and-sustainability/supply-chain-responsibility/nielsen-supplier-code-of-conduct/",
]
KEYWORDS = ("policy", "policies", "procedure", "procedures", "process", "guideline", "guidelines", "governance", "conduct", "contract", "agreement", "compliance", "procurement", "supplier", "risk", "privacy", "charter", "bylaws", "regulation", "manual", "handbook", "ethics", "anti-corruption", "anti-bribery", "whistleblow", "human-rights", "internal-control", "audit", "sustainability", "safety", "employee", "training", "download", "documents", "reports", "corporate", "quy-trinh", "quy-dinh", "chinh-sach", "hop-dong", "noi-quy", "quy-che", "dieu-le", "bao-cao", "van-ban", "tai-lieu")
EXTENSIONS = {".pdf", ".docx", ".doc", ".txt"}
CONTENT_TYPES = {"application/pdf": ".pdf", "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx", "application/msword": ".doc", "text/plain": ".txt", "application/x-pdf": ".pdf"}
UA = "PublicCorporateDocsCrawler/1.0 (educational research; contact: replace-with-your-email@example.com)"
MAX_BYTES = 20 * 1024 * 1024
LOG = logging.getLogger("crawler")
def clean_url(url):
    return urldefrag(url)[0].strip()
def host(url):
    return urlparse(url).netloc.lower()
def is_document_link(url):
    return Path(unquote(urlparse(url).path).lower()).suffix in EXTENSIONS
def relevant(text):
    return any(word in text.lower() for word in KEYWORDS)
def session_factory():
    session = requests.Session()
    session.headers.update({"User-Agent": UA, "Accept": "text/html,application/pdf,application/octet-stream,*/*"})
    retry = Retry(total=2, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504], respect_retry_after_header=True)
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session
class Crawler:
    def __init__(self, target, max_pages, delay, output, max_depth):
        self.target, self.max_pages, self.delay, self.max_depth = target, max_pages, delay, max_depth
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.output.parent / "metadata.csv"
        self.session = session_factory()
        self.robots, self.last_request = {}, {}
        self.seen_urls, self.hashes = set(), set()
        self.count = 0
        self._read_existing()
    def _read_existing(self):
        if self.metadata_file.exists():
            with self.metadata_file.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    filename = row.get("filename", "")
                    if filename and (self.output / filename).is_file():
                        self.count += 1
                        self.seen_urls.add(row.get("url", ""))
                        self.hashes.add(row.get("sha256", ""))
        LOG.info("Existing documents: %d", self.count)
    def allowed(self, url):
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.netloc or p.username or p.password:
            return False
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self.robots:
            rp = RobotFileParser()
            rp.set_url(origin + "/robots.txt")
            try:
                res = self.session.get(origin + "/robots.txt", timeout=(8, 15), allow_redirects=False)
                if res.status_code in (404, 410):
                    rp.parse([])
                elif res.status_code == 200:
                    rp.parse(res.text.splitlines())
                else:
                    LOG.warning("Cannot verify robots.txt for %s (%s)", origin, res.status_code)
                    rp = None
                res.close()
            except requests.RequestException:
                LOG.warning("Cannot read robots.txt for %s", origin)
                rp = None
            self.robots[origin] = rp
        rp = self.robots[origin]
        return rp is not None and rp.can_fetch(UA, url)
    def get(self, url, stream=False):
        # Check each redirect target before following it, including file CDN hosts.
        for _ in range(6):
            if not self.allowed(url):
                return None
            domain = host(url)
            elapsed = time.monotonic() - self.last_request.get(domain, 0)
            if elapsed < self.delay:
                time.sleep(self.delay - elapsed)
            self.last_request[domain] = time.monotonic()
            try:
                response = self.session.get(url, timeout=(10, 30), stream=True, allow_redirects=False)
                if response.status_code in (301, 302, 303, 307, 308):
                    next_url = clean_url(urljoin(url, response.headers.get("Location", "")))
                    response.close()
                    if not next_url or next_url == url:
                        return None
                    url = next_url
                    continue
                response.raise_for_status()
                return response
            except requests.RequestException as exc:
                LOG.debug("Request failed %s: %s", url, exc)
                return None
        return None
    def store(self, url, label=""):
        if self.count >= self.target or url in self.seen_urls:
            return
        self.seen_urls.add(url)
        response = self.get(url, stream=True)
        if response is None:
            return
        try:
            final_url = clean_url(response.url)
            if final_url in self.seen_urls and final_url != url:
                return
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].lower().strip()
            suffix = CONTENT_TYPES.get(content_type) or Path(unquote(urlparse(final_url).path).lower()).suffix
            if suffix not in EXTENSIONS or content_type in ("text/html", "application/xhtml+xml"):
                return
            try:
                if int(response.headers.get("Content-Length", "0") or 0) > MAX_BYTES:
                    return
            except ValueError:
                pass
            data = bytearray()
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    data.extend(chunk)
                    if len(data) > MAX_BYTES:
                        return
            if len(data) < 100:
                return
            if suffix == ".pdf" and not data.startswith(b"%PDF-"):
                return
            if suffix == ".docx" and not data.startswith(b"PK"):
                return
            if suffix == ".doc" and not data.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
                return
            if suffix == ".txt" and b"\x00" in data[:2048]:
                return
            digest = hashlib.sha256(data).hexdigest()
            if digest in self.hashes:
                return
            index = self.count + 1
            filename = f"company_document_{index:03d}{suffix}"
            while (self.output / filename).exists():
                index += 1
                filename = f"company_document_{index:03d}{suffix}"
            path = self.output / filename
            path.write_bytes(data)
            fields = ["filename", "title", "url", "type", "size_bytes", "sha256"]
            first = not self.metadata_file.exists() or self.metadata_file.stat().st_size == 0
            with self.metadata_file.open("a", encoding="utf-8-sig" if first else "utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                if first:
                    writer.writeheader()
                writer.writerow({"filename": filename, "title": label or unquote(Path(urlparse(final_url).path).name), "url": final_url, "type": suffix, "size_bytes": len(data), "sha256": digest})
            self.hashes.add(digest)
            self.seen_urls.add(final_url)
            self.count += 1
            LOG.info("[%d/%d] %s <- %s", self.count, self.target, filename, final_url)
        finally:
            response.close()
    def crawl(self, seeds):
        queue = deque((clean_url(u), 0) for u in seeds)
        queued = {clean_url(u) for u in seeds}
        pages = 0
        while queue and self.count < self.target and pages < self.max_pages:
            url, depth = queue.popleft()
            if is_document_link(url):
                self.store(url)
                continue
            response = self.get(url)
            if response is None:
                continue
            try:
                ctype = response.headers.get("Content-Type", "").lower()
                if "text/html" not in ctype:
                    if any(x in ctype for x in ("pdf", "word", "text/plain", "octet-stream")):
                        self.store(url)
                    continue
                data = bytearray()
                for chunk in response.iter_content(65536):
                    data.extend(chunk)
                    if len(data) > 2_000_000:
                        break
                pages += 1
                soup = BeautifulSoup(bytes(data), "html.parser")
                for a in soup.select("a[href]"):
                    href = a.get("href", "").strip()
                    if not href or href.lower().startswith(("mailto:", "tel:", "javascript:")):
                        continue
                    link = clean_url(urljoin(response.url, href))
                    if urlparse(link).scheme not in ("http", "https"):
                        continue
                    label = a.get_text(" ", strip=True)[:150]
                    hint = f"{link} {label}"
                    if is_document_link(link) or (relevant(hint) and re.search(r"\b(download|attachment)\b", hint, re.I)):
                        self.store(link, label)
                        if self.count >= self.target:
                            break
                    elif depth < self.max_depth and host(link) == host(response.url) and relevant(hint) and link not in queued:
                        queued.add(link)
                        queue.append((link, depth + 1))
                LOG.info("Scanned %d/%d pages | saved %d/%d | queue %d", pages, self.max_pages, self.count, self.target, len(queue))
            finally:
                response.close()
        LOG.info("Finished: %d documents in %s", self.count, self.output)
        if self.count < self.target:
            LOG.warning("Target not reached: add more public document directory pages to SEEDS.")
def main():
    parser = argparse.ArgumentParser(description="Crawl public corporate documents (PDF/DOCX/DOC/TXT)")
    parser.add_argument("--target", type=int, default=650)
    parser.add_argument("--max-pages", type=int, default=3000)
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--output", default="data/raw")
    args = parser.parse_args()
    if not 1 <= args.target <= 10000:
        parser.error("--target must be between 1 and 10000")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    crawler = Crawler(args.target, args.max_pages, max(args.delay, 1.0), args.output, args.max_depth)
    crawler.crawl(SEEDS)
if __name__ == "__main__":
    main()
