"""Measure UCI #379 features from source-labeled URL observations.

Run this script in an isolated filesystem/process namespace (see file footer).
CSV rows preserve the ARFF spelling popUpWidnow and target values -1/+1.
Rules follow Abdelhamid, Ayesh and Thabtah (2014), DOI 10.1016/j.eswa.2014.03.019.
The ARFF is the authority for column names and the binary IP flag.

Approximate features and observable evidence:
* Tranco replaces Alexa. <=150,000 gives 1; lower traffic in the top million
  gives 0; absence from the top million gives -1. A truncated ranking
  is a different proxy and is explicitly recorded if enabled.
* TLS uses validation against the OS trust store. Valid HTTPS certificates
  with lifetimes below the historical two-year limit are coded 0. Plain HTTP
  is -1. Failed certificate validation prevents HTML measurement.
* Popup/right-click tests use inline handlers and script patterns from HTML.
  External scripts, dynamically generated markup and UI behavior are unobserved.
* SFH takes the minimum code over existing static forms. An explicitly empty
  action is -1, a cross-site action is 0, and a same-site action is 1. No form
  is coded 1, with the zero form count available in the audit.
* Resource and link ratios use static tags, relative URL resolution and the
  Public Suffix List. A zero denominator gives 0 percent with count 0.
* Domain age is the registry RDAP registration date and a six-month cutoff.
  Registration of the current domain lifecycle is not a historical archive.

Blank fields exist in the audit only. Raw HTTP response bodies are held only
in memory. URLs in sources.csv are data and may still lead to phishing pages.
"""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import ctypes
from datetime import datetime, timezone
from functools import lru_cache
import gzip
from hashlib import sha256
from html.parser import HTMLParser
import http.client
import ipaddress
import json
from pathlib import Path
import re
import socket
import ssl
import time
from urllib.parse import quote, urljoin, urlsplit


FEATURES = [
    "SFH", "popUpWidnow", "SSLfinal_State", "Request_URL", "URL_of_Anchor",
    "web_traffic", "URL_Length", "age_of_domain", "having_IP_Address", "Result",
]
CUTOFF = "2016-11-01"
MAX_HTML = 1_500_000
UA = "StarfishCoursework/1.0"
CA = ssl.create_default_context()
PSL = ctypes.CDLL("libpsl.so.5")
PSL.psl_builtin.restype = ctypes.c_void_p
PSL.psl_registrable_domain.argtypes = (ctypes.c_void_p, ctypes.c_char_p)
PSL.psl_registrable_domain.restype = ctypes.c_char_p
PSL.psl_is_public_suffix2.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int)
CTX = PSL.psl_builtin()


def public_only(address):
    ip = ipaddress.ip_address(address)
    if not ip.is_global or ip.is_multicast or ip in ipaddress.ip_network("198.20.0.0/16"):
        raise ValueError("Nonpublic address")
    return ip


def ip_literal(host):
    try:
        return bool(ipaddress.ip_address(host))
    except ValueError:
        try:
            socket.inet_aton(host)
            return True
        except OSError:
            return False


def split_url(url):
    if any(ord(char) < 32 or ord(char) == 127 for char in url) or "\\" in url:
        raise ValueError("Unsafe URL characters")
    parts = urlsplit(url)
    if parts.scheme not in {"https", "http"} or parts.username is not None or not parts.hostname:
        raise ValueError("Unsupported URL")
    expected = 443 if parts.scheme == "https" else 80
    if parts.port not in {None, expected}:
        raise ValueError("Unsupported URL port")
    return parts


def site_domain(host):
    if ip_literal(host):
        return host
    host = host.rstrip(".").encode("idna")
    result = PSL.psl_registrable_domain(CTX, host)
    return (result or host).decode()


def registry_domain(host):
    labels = host.rstrip(".").encode("idna").split(b".")
    for start in range(len(labels) - 1):
        suffix = b".".join(labels[start + 1:])
        if PSL.psl_is_public_suffix2(CTX, suffix, 5):
            return b".".join(labels[start:]).decode()
    return host


class Network:
    def __init__(self, interface, resolver_socket=None):
        self.interface = interface
        self.resolver_socket = resolver_socket

    def connection(self, host, port, tls, address):
        address = public_only(address)
        sock = socket.socket(socket.AF_INET6 if address.version == 6 else socket.AF_INET)
        try:
            sock.settimeout(7)
            if self.interface:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, self.interface.encode() + b"\0")
            sock.connect((str(address), port))
            if tls:
                sock = CA.wrap_socket(sock, server_hostname=host)
            return sock
        except BaseException:
            sock.close()
            raise

    @lru_cache(maxsize=6000)
    def addresses(self, host):
        if ip_literal(host):
            if ":" not in host:
                host = socket.inet_ntoa(socket.inet_aton(host))
            return (str(public_only(host)),)
        if not self.interface:
            items = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
            return tuple(dict.fromkeys(str(public_only(item[4][0])) for item in items))
        if self.resolver_socket:
            interface_index = socket.if_nametoindex(self.interface)
            request = {
                "method": "io.systemd.Resolve.ResolveHostname",
                "parameters": {"ifindex": interface_index, "name": host, "family": socket.AF_INET},
            }
            with socket.socket(socket.AF_UNIX) as resolver:
                resolver.settimeout(8)
                resolver.connect(self.resolver_socket)
                resolver.sendall(json.dumps(request).encode() + b"\0")
                chunks = bytearray()
                while len(chunks) < 64_000 and not chunks.endswith(b"\0"):
                    part = resolver.recv(4096)
                    if not part:
                        break
                    chunks.extend(part)
                response = json.loads(chunks.split(b"\0", 1)[0])
            if "error" in response:
                raise OSError("Interface DNS: " + response["error"].split(".")[-1])
            return tuple(
                str(public_only(socket.inet_ntoa(bytes(row["address"]))))
                for row in response["parameters"]["addresses"]
            )
        error = None
        for ip in ("1.1.1.1", "1.0.0.1"):
            try:
                status, _, data, _ = self.once(
                    f"https://one.one.one.one/dns-query?name={quote(host)}&type=A",
                    ip, "application/dns-json", 64_000,
                )
                if status != 200:
                    raise OSError(f"DoH HTTP {status}")
                values = json.loads(data)
                return tuple(str(public_only(row["data"])) for row in values.get("Answer", []) if row["type"] == 1)
            except (OSError, ValueError) as failure:
                error = failure
        raise OSError(f"Direct DNS failed: {error}")

    def once(self, url, address, accept, limit):
        parts = split_url(url)
        host = parts.hostname.encode("idna").decode()
        tls = parts.scheme == "https"
        port = 443 if tls else 80
        conn = http.client.HTTPConnection(host, port, timeout=7)
        try:
            conn.sock = self.connection(host, port, tls, address)
            certificate = conn.sock.getpeercert() if tls else {}
            path = quote(parts.path or "/", safe="/%!$&'()*+,;=:@-._~")
            if parts.query:
                path += "?" + quote(parts.query, safe="/?%!$&'()*+,;=:@-._~[]")
            conn.request("GET", path, headers={"Accept": accept, "Accept-Encoding": "identity", "User-Agent": UA})
            response = conn.getresponse()
            headers = dict((key.lower(), value) for key, value in response.getheaders())
            data = b""
            if response.status == 200:
                media = response.headers.get_content_type()
                allowed = {"text/html", "application/xhtml+xml"} if accept == "text/html" else {
                    "application/json", "application/rdap+json", "application/dns-json",
                }
                if media not in allowed or "attachment" in headers.get("content-disposition", "").lower():
                    raise ValueError(f"Unexpected media type: {media}")
                if headers.get("content-encoding", "identity") != "identity":
                    raise ValueError("Unexpected content encoding")
                if int(headers.get("content-length", "0")) > limit:
                    raise ValueError("Body exceeds size limit")
                if accept == "text/html":
                    prefix = response.read(256)
                    if prefix.startswith((b"MZ", b"\x7fELF", b"PK\x03\x04", b"#!")) or b"\0" in prefix:
                        raise ValueError("Binary response mislabeled as HTML")
                    data = prefix + response.read(limit + 1 - len(prefix))
                else:
                    data = response.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("Body exceeds size limit")
            return response.status, headers, data, certificate
        finally:
            conn.close()

    def get(self, url, accept, limit):
        original = url
        for _ in range(5):
            parts = split_url(url)
            addresses = self.addresses(parts.hostname)
            if not addresses:
                raise OSError("No public DNS records")
            error = None
            for address in addresses[:2]:
                try:
                    status, headers, data, cert = self.once(url, address, accept, limit)
                    break
                except (OSError, http.client.HTTPException) as failure:
                    error = failure
            else:
                raise OSError(str(error))
            if status in {301, 302, 303, 307, 308} and headers.get("location"):
                url = urljoin(url, headers["location"])
                if split_url(original).scheme == "https" and split_url(url).scheme == "http" and accept != "text/html":
                    raise ValueError("HTTPS downgrade during metadata request")
                continue
            if status != 200:
                raise OSError(f"HTTP {status}")
            return url, data, cert, headers
        raise OSError("Redirect limit reached")


class Markup(HTMLParser):
    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.forms = []
        self.anchors = []
        self.assets = []
        self.popup_text = []
        self.context_handlers = []
        self.base = ""
        self.has_password = False
        self.in_script = False
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrib = dict(attrs)
        if tag == "form":
            self.forms.append(attrib.get("action") or "")
        if tag == "a":
            self.anchors.append(attrib.get("href") or "")
        if tag == "input" and (attrib.get("type") or "").lower() == "password":
            self.has_password = True
        if tag == "base" and not self.base:
            self.base = attrib.get("href") or ""
        if tag in {"img", "script", "iframe", "audio", "video", "source", "embed", "object", "link"}:
            prop = "href" if tag == "link" else ("data" if tag == "object" else "src")
            address = attrib.get(prop)
            if address and (tag != "link" or "stylesheet" in (attrib.get("rel") or "").split()):
                self.assets.append(address)
        if tag == "script":
            self.in_script = not attrib.get("src")
        for key, value in attrs:
            if key == "oncontextmenu" and value:
                self.context_handlers.append(value)
            if key.startswith("on") and value:
                self.popup_text.append(value)

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_script = False

    def handle_data(self, data):
        if self.in_script:
            self.popup_text.append(data)


def percent_code(value, lower, upper):
    if value < lower:
        return 1
    return 0 if value <= upper else -1


def document_features(body, url):
    page = Markup(body)
    base = urljoin(url, page.base)
    domain = site_domain(split_url(url).hostname)

    def external(ref):
        try:
            parts = split_url(urljoin(base, ref))
        except ValueError:
            return False
        return site_domain(parts.hostname) != domain

    form_values = [
        -1 if not action.strip() or action.strip().lower() == "about:blank"
        else 0 if external(action) else 1 for action in page.forms
    ]
    assets = sum(external(ref) for ref in page.assets)
    anchors = sum(
        not ref.strip() or ref.lstrip().lower().startswith(("#", "javascript:", "about:blank"))
        or external(ref) for ref in page.anchors
    )
    scripts = "\n".join(page.popup_text)
    prompts = bool(re.search(r"\b(?:window\s*\.\s*)?prompt\s*\(", scripts, re.I))
    popup = bool(re.search(r"\bwindow\s*\.\s*open\s*\(|\bshowModalDialog\s*\(", scripts, re.I))
    handlers = "\n".join(page.context_handlers) + "\n" + "\n".join(
        re.findall(r"contextmenu[^\n]{0,400}", scripts, re.I)
    )
    context_alert = bool(re.search(r"\balert\s*\(", handlers, re.I))
    context_disabled = bool(re.search(r"return\s+false\b|\bpreventDefault\s*\(", handlers, re.I))
    percentages = (
        100 * assets / len(page.assets) if page.assets else 0,
        100 * anchors / len(page.anchors) if page.anchors else 0,
    )
    values = [
        min(form_values, default=1), 0 if context_alert else -1 if context_disabled else 1,
        -1 if percentages[0] >= 61 else percent_code(percentages[0], 22, 61),
        percent_code(percentages[1], 31, 67),
    ]
    evidence = dict(
        forms=len(page.forms), form_actions=json.dumps(page.forms, ensure_ascii=False),
        html_assets=len(page.assets), external_assets=assets, html_anchors=len(page.anchors),
        unsafe_anchors=anchors, popup_pattern=int(popup), prompt_pattern=int(prompts),
        context_alert=int(context_alert), context_disabled=int(context_disabled),
        password_input_present=int(page.has_password),
    )
    return values, evidence


def date_registration(network, roots, domain):
    if ip_literal(domain):
        return "", ""
    endpoint = roots.get(domain.rsplit(".", 1)[-1])
    if not endpoint:
        return "", ""
    url = f"{endpoint.rstrip('/')}/domain/{quote(domain)}"
    _, data, _, _ = network.get(url, "application/rdap+json", 450_000)
    rdap = json.loads(data)
    returned = (rdap.get("ldhName") or "").rstrip(".").lower()
    if returned != domain.lower():
        raise ValueError("RDAP domain mismatch")
    dates = [
        event["eventDate"][:10] for event in rdap.get("events", [])
        if event.get("eventAction") == "registration" and event.get("eventDate")
    ]
    return min(dates, default=""), url


def candidate_rows(args, ranks):
    if args.candidate_csv:
        with args.candidate_csv.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                yield row["url"], row["source_id"], row["source_url"], row["observed_at"], row["source"], None
        if args.kind == "legitimate":
            return
    if args.kind == "legitimate":
        for domain, rank in ranks.items():
            yield "https://" + domain + "/", domain, args.ranking_url, args.ranking_date, "Tranco", rank
        return
    if args.phishtank:
        with gzip.open(args.phishtank, "rt", encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["verified"] == row["online"] == "yes" and row["submission_time"][:10] > CUTOFF:
                    yield row["url"], row["phish_id"], row["phish_detail_url"], row["submission_time"], "PhishTank", None
    if args.feed:
        for index, line in enumerate(args.feed.read_text().splitlines(), 1):
            if line.strip():
                yield line.strip(), str(index), args.feed_url, args.feed_date, "OpenPhish", None
    if args.phishstats:
        for row in json.loads(args.phishstats.read_text()):
            if row["date"][:10] > CUTOFF:
                yield row["url"], str(row["id"]), "https://api.phishstats.info/api/phishing", row["date"], "PhishStats", None


def collect(args):
    with args.ranking.open(newline="") as file:
        ranks = {domain.lower(): int(rank) for rank, domain in csv.reader(file) if rank.isdecimal() and domain}
    if not ranks:
        raise ValueError("The Tranco ranking is empty")
    if args.ranking_complete and (len(ranks) != 1_000_000 or max(ranks.values()) != 1_000_000):
        raise ValueError("A complete Tranco top-million list is required for --ranking-complete")
    bootstrap = json.loads(args.bootstrap.read_text())
    roots = {suffix: urls[0] for suffixes, urls in bootstrap["services"] for suffix in suffixes if urls[0].startswith("https://")}
    network = Network(args.interface, args.resolver_socket)
    since = datetime.fromisoformat(CUTOFF).date()

    @lru_cache(maxsize=5000)
    def registration(domain):
        return date_registration(network, roots, domain)

    def process(candidate):
        url, source_id, source_url, observation, source, rank = candidate
        record = dict(
            original_url=url, source=source, source_id=source_id, source_url=source_url,
            source_observed_at=observation, collected_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        try:
            parts = split_url(url)
            host = parts.hostname
            identity = site_domain(host)
            registrable = registry_domain(host)
            record.update(site_domain=identity, registry_domain=registrable)
            record.update(
                URL_Length=percent_code(len(url), 54, 75),
                having_IP_Address=int(ip_literal(host)), Result=1 if args.kind == "legitimate" else -1,
            )
            ranked = rank if rank is not None else ranks.get(identity)
            record["tranco_rank"] = ranked
            record["tranco_list"] = args.ranking_url
            cutoff_rank = max_rank if args.ranking_complete else min(max_rank, 150_000)
            if ranked is not None:
                record["web_traffic"] = 1 if ranked <= 150_000 else 0
            elif args.ranking_complete:
                record["web_traffic"] = -1
            elif args.unranked_prefix and max_rank >= args.unranked_prefix:
                record["web_traffic"] = -1
                record["traffic_proxy"] = f"absent from Tranco top {cutoff_rank}; full presence unknown"

            try:
                date, rdap_url = registration(registrable)
            except (ValueError, OSError, http.client.HTTPException) as error:
                raise ValueError(f"RDAP lookup failed: {error}") from error
            record.update(domain_registered_on=date, rdap_url=rdap_url)
            if not date:
                raise ValueError("No verifiable registration date")
            registration_date = datetime.fromisoformat(date).date()
            if registration_date <= since:
                raise ValueError("Domain registration predates cutoff")
            now = datetime.now(timezone.utc).date()
            months = (now.year - registration_date.year) * 12 + now.month - registration_date.month
            record["age_of_domain"] = 1 if months > 6 or months == 6 and now.day >= registration_date.day else -1
            try:
                final, html, cert, headers = network.get(url, "text/html", MAX_HTML)
            except OSError:
                if args.kind != "legitimate":
                    raise
                final, html, cert, headers = network.get("https://www." + host + "/", "text/html", MAX_HTML)
            text = html.decode("utf-8", errors="replace")
            site_final = site_domain(split_url(final).hostname)
            title = re.search(r"<title[^>]*>([^<]{0,250})</title\s*>", text, re.I)
            record.update(
                final_url=final, final_site_domain=site_final, http_status=200,
                html_sha256=sha256(html).hexdigest(),
                html_title=" ".join(title[1].split()) if title else "",
            )
            if site_final != identity:
                raise ValueError("Redirected to another site")
            if re.search(r"<title[^>]*>\s*(just a moment|attention required|access denied|page not found|"
                         r"domain parked|captcha|site not found|account suspended|404\b)", text, re.I):
                raise ValueError("Challenge, error or parking page")
            if re.search(r"<meta[^>]+http-equiv\s*=\s*['\"]?refresh", text, re.I):
                raise ValueError("HTML refresh page")
            values, evidence = document_features(text, final)
            record.update(evidence)
            if args.require_form and not evidence["forms"]:
                raise ValueError("No current static form on an archival candidate")
            record.update(zip(("SFH", "popUpWidnow", "Request_URL", "URL_of_Anchor"), values, strict=True))
            if cert:
                lifetime = (ssl.cert_time_to_seconds(cert["notAfter"]) - ssl.cert_time_to_seconds(cert["notBefore"])) / 86400
                record["tls_certificate_days"] = int(lifetime)
                record["SSLfinal_State"] = 1 if lifetime >= 730 else 0
            else:
                record["SSLfinal_State"] = -1
            missing = [key for key in FEATURES if key not in record]
            if missing:
                raise ValueError("Missing features: " + ", ".join(missing))
            record["status"] = "eligible"
        except (ValueError, OSError, http.client.HTTPException, UnicodeError) as error:
            record.update(status="excluded", reason=str(error))
        return record

    max_rank = max(ranks.values())
    args.output.mkdir(parents=True, exist_ok=True)
    audit_path = args.output / f"{args.kind}_audit.csv"
    records = []
    if args.resume and audit_path.exists():
        with audit_path.open(newline="", encoding="utf-8") as file:
            records = list(csv.DictReader(file))
    rows = [record for record in records if record["status"] == "included"]
    selected = {record["site_domain"] for record in rows}
    selected_final = {record["final_site_domain"] for record in rows}
    seen = {record["original_url"] for record in records}
    def unprocessed():
        for candidate in candidate_rows(args, ranks):
            if candidate[0] not in seen:
                seen.add(candidate[0])
                yield candidate

    raw = unprocessed()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = set()
        while pending or len(rows) < args.count:
            while len(pending) < args.workers and len(rows) < args.count:
                candidate = next(raw, None)
                if candidate is None:
                    break
                pending.add(pool.submit(process, candidate))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                record = future.result()
                if record["status"] == "eligible":
                    identity = record["site_domain"]
                    final_identity = record["final_site_domain"]
                    if identity in selected or final_identity in selected_final:
                        record.update(status="excluded", reason="Repeated site domain")
                    elif len(rows) < args.count:
                        record["status"] = "included"
                        record["class_row"] = len(rows) + 1
                        selected.add(identity)
                        selected_final.add(final_identity)
                        rows.append(record)
                records.append(record)
            write_csv(audit_path, records)
            if len(records) % 10 < len(done):
                print(args.kind, len(rows), len(records), flush=True)
    print(Counter((r["status"], r.get("reason", "")) for r in records).most_common(20), flush=True)


def write_csv(path, rows, columns=None):
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def export(args):
    selected = []
    for kind in ("legitimate", "phishing"):
        with (args.input / f"{kind}_audit.csv").open(newline="", encoding="utf-8") as file:
            audit = list(csv.DictReader(file))
        rows = [row for row in audit if row["status"] == "included"]
        if len(rows) != args.count:
            raise ValueError(f"Expected {args.count} {kind} sites; have {len(rows)}")
        selected.extend(rows)
    if len({row["site_domain"] for row in selected}) != len(selected):
        raise ValueError("Repeated domain across classes")
    if args.tranco_cache:
        cache = json.loads(args.tranco_cache.read_text())
        for row in selected:
            entry = cache.get(row["site_domain"])
            if entry is None and not row.get("traffic_proxy"):
                continue
            if entry is None:
                raise ValueError("Missing Tranco API result for an included site")
            rank = entry["rank"]
            row["traffic_proxy"] = ""
            row["tranco_rank"] = rank if rank is not None else ""
            row["tranco_rank_source"] = entry["source"]
            row["tranco_rank_date"] = entry["date"]
            row["web_traffic"] = -1 if rank is None or rank > 1_000_000 else (1 if rank <= 150_000 else 0)
    args.output.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(selected, 1):
        row["dataset_row"] = index
    write_csv(args.output / "website_phishing.csv", selected, FEATURES)
    tracked = ["dataset_row", "original_url", "source", "source_id", "source_url",
               "source_observed_at", "collected_at_utc", "final_url", *FEATURES]
    audit_only = {"status", "reason", "class_row"}
    if args.tranco_cache:
        audit_only.add("traffic_proxy")
    columns = list(dict.fromkeys(tracked + [key for row in selected for key in row if key not in audit_only]))
    write_csv(args.output / "sources.csv", selected, columns)


def rank_sites(args):
    """Resolve the full dated Tranco rank for sites with only a rank-prefix proxy."""
    from direct_http import download

    cache = json.loads(args.cache.read_text()) if args.cache.exists() else {}
    domains = set()
    for path in args.input.glob("*_audit.csv"):
        with path.open(newline="", encoding="utf-8") as file:
            domains.update(
                row["site_domain"] for row in csv.DictReader(file)
                if row["status"] in {"included", "eligible"} and row.get("traffic_proxy")
            )
    for domain in sorted(domains - cache.keys()):
        url = "https://tranco-list.eu/api/ranks/domain/" + quote(domain)
        try:
            data = json.loads(download(url, args.interface, timeout=16, max_bytes=200_000))
            if data["domain"].lower().rstrip(".") != domain:
                raise ValueError("Returned domain does not match")
            ranks = {item["date"]: item["rank"] for item in data["ranks"]}
            cache[domain] = {"rank": ranks.get(args.date), "date": args.date, "source": url}
            temp = args.cache.with_suffix(".tmp")
            temp.write_text(json.dumps(cache))
            temp.replace(args.cache)
        except (ValueError, KeyError, OSError) as error:
            print(f"Tranco lookup failed: {error}", flush=True)
        time.sleep(1.05)
    print(f"{len(domains & cache.keys())}/{len(domains)} current domain ranks resolved", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    scan = sub.add_parser("collect")
    scan.add_argument("kind", choices=("legitimate", "phishing"))
    scan.add_argument("--interface", help="Bind connections and DoH lookups to this Linux network interface")
    scan.add_argument("--resolver-socket", help="Optional systemd-resolved Varlink socket for interface-specific DNS")
    scan.add_argument("--ranking", type=Path, required=True)
    scan.add_argument("--ranking-url", required=True)
    scan.add_argument("--ranking-date", required=True)
    scan.add_argument("--ranking-complete", action="store_true")
    scan.add_argument("--unranked-prefix", type=int, help="Record an explicit rank-prefix proxy for missing domains")
    scan.add_argument("--bootstrap", type=Path, required=True)
    scan.add_argument("--feed", type=Path)
    scan.add_argument("--feed-url")
    scan.add_argument("--feed-date")
    scan.add_argument("--phishtank", type=Path)
    scan.add_argument("--phishstats", type=Path)
    scan.add_argument("--candidate-csv", type=Path, help="Preselected source URLs with publisher and observation provenance")
    scan.add_argument("--output", type=Path, required=True)
    scan.add_argument("--count", type=int, default=50)
    scan.add_argument("--workers", type=int, default=12)
    scan.add_argument("--resume", action="store_true", help="Continue from the audit in the output directory")
    scan.add_argument("--require-form", action="store_true", help="Only measure archival phishing candidates with a current static form")
    publish = sub.add_parser("export")
    publish.add_argument("--input", type=Path, required=True)
    publish.add_argument("--output", type=Path, required=True)
    publish.add_argument("--count", type=int, default=50)
    publish.add_argument("--tranco-cache", type=Path)
    rank = sub.add_parser("rank")
    rank.add_argument("--input", type=Path, required=True)
    rank.add_argument("--cache", type=Path, required=True)
    rank.add_argument("--date", required=True)
    rank.add_argument("--interface")
    args = parser.parse_args()
    if args.action == "collect":
        if args.kind == "phishing" and not (args.phishtank or args.feed or args.phishstats or args.candidate_csv):
            parser.error("Provide at least one source feed for the phishing class")
        if args.feed and not (args.feed_url and args.feed_date):
            parser.error("--feed requires --feed-url and --feed-date")
        collect(args)
    elif args.action == "export":
        export(args)
    else:
        rank_sites(args)


if __name__ == "__main__":
    main()
