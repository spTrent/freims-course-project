"""Fetch licensed Commons photographs, generate review sheets and export accepted JPGs."""

import argparse
from collections import Counter
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from html import unescape
import io
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFile, ImageOps
from scipy.fft import dctn

from direct_http import download

API = "https://commons.wikimedia.org/w/api.php"
LICENSE = re.compile(r"^(CC BY(?:-SA)? [1-4]\.\d|CC0|Public domain)$", re.I)
AFTER = "2019-11-25"
ORIGINAL_SHA = "155669af0d151ab16dc20465cc67e607774a3527c024edb5e512ac8517f4eb05"
CATEGORY_EXCLUDE = re.compile(
    r"taken (with|by)|photographs by|videos|logos|screenshots|controllers|by date|by country|"
    r"by location|by operator|by registration|aerial (photographs|views)|camera views|"
    r"maps|renderings|drawings|insignia|protests|strikes|attacks|wars|missiles", re.I,
)


def api(interface, **params):
    response = json.loads(download(f"{API}?{urlencode(dict(action='query', format='json', formatversion=2, **params))}", interface))
    if "error" in response:
        raise OSError(response["error"]["info"])
    return response


def catalog(roots, interface, depth, width):
    groups = {name.replace("_", " "): 0 for name in roots}
    pages = {}
    seen = set()
    for level in range(depth + 1):
        active = [name for name, date in groups.items() if date == level]
        with ThreadPoolExecutor(max_workers=5) as pool:
            def files(category):
                options = dict(
                    generator="categorymembers", gcmtitle=f"Category:{category}",
                    gcmtype="file|subcat", gcmlimit=40, prop="imageinfo",
                    iiprop="url|size|timestamp|mime|extmetadata|sha1",
                    iiextmetadatafilter="DateTimeOriginal|LicenseShortName|LicenseUrl|Artist|Credit|UsageTerms|AttributionRequired",
                    iiurlwidth=width, iiextmetadatalanguage="en",
                )
                found = []
                for _ in range(4):
                    response = api(interface, **options)
                    found.extend(response.get("query", {}).get("pages", []))
                    if "continue" not in response:
                        break
                    options.update(response["continue"])
                return found

            for category, future in zip(active, (pool.submit(files, cat) for cat in active)):
                try:
                    items = future.result()
                except Exception as error:
                    print(f"{category}: {error}", flush=True)
                    continue
                count = 0
                for item in items:
                    if item["ns"] == 14:
                        subcat = item["title"].removeprefix("Category:")
                        if subcat not in groups and not CATEGORY_EXCLUDE.search(subcat):
                            groups[subcat] = level + 1
                        continue
                    ident = item["pageid"]
                    if ident in seen:
                        continue
                    seen.add(ident)
                    info = item.get("imageinfo", [{}])[0]
                    if info.get("mime") not in {"image/jpeg", "image/png"}:
                        continue
                    metadata = {k: v["value"] for k, v in info.get("extmetadata", {}).items()}
                    license_name = metadata.get("LicenseShortName", "")
                    if not LICENSE.fullmatch(license_name) or info["timestamp"][:10] <= AFTER:
                        continue
                    date = metadata.get("DateTimeOriginal", "")
                    year = re.search(r"\b(19\d{2}|20\d{2})\b", date)
                    if year and int(year[0]) < 2020 and re.match(r"\d{4}-\d{2}-\d{2}", date) and date[:10] <= AFTER:
                        continue
                    if year and int(year[0]) < 2019:
                        continue
                    pages[ident] = {
                        "id": ident, "title": item["title"], "source": "Wikimedia Commons",
                        "source_page": info["descriptionurl"], "original_url": info["url"],
                        "download_url": info.get("thumburl") or info["url"],
                        "published_at_utc": info["timestamp"], "capture_date_source": date,
                        "license": license_name, "license_url": metadata.get("LicenseUrl", ""),
                        "author": clean(metadata.get("Artist", "")), "credit": clean(metadata.get("Credit", "")),
                        "category": category, "source_sha1": info["sha1"],
                    }
                    count += 1
                print(f"{category}: {count} candidates", flush=True)
    return pages


def clean(text):
    return " ".join(unescape(re.sub(r"<[^>]*>", " ", text)).split())


def fingerprint(path):
    with Image.open(path) as source:
        small = ImageOps.exif_transpose(source).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    bits = []
    for mirrored in (small, ImageOps.mirror(small)):
        for rotation in range(4):
            block = dctn(np.rot90(np.asarray(mirrored), rotation).astype(float), norm="ortho")[:8, :8].ravel()
            values = block > np.median(block[1:])
            values[0] = False
            bits.append(int.from_bytes(np.packbits(values).tobytes()))
    return bits


def original_hashes(archive, cache):
    checksum = sha256(archive.read_bytes()).hexdigest()
    if checksum != ORIGINAL_SHA:
        raise ValueError(f"Unexpected Mendeley Database1.zip SHA-256: {checksum}")
    if cache.exists():
        return json.loads(cache.read_text())
    hashes = []
    truncated = 0
    unreadable = []
    with ZipFile(archive) as source:
        for item in source.infolist():
            if Path(item.filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            data = source.read(item)
            try:
                value = fingerprint(io.BytesIO(data))[0]
            except OSError:
                ImageFile.LOAD_TRUNCATED_IMAGES = True
                try:
                    value = fingerprint(io.BytesIO(data))[0]
                    truncated += 1
                except OSError:
                    unreadable.append(item.filename)
                    continue
                finally:
                    ImageFile.LOAD_TRUNCATED_IMAGES = False
            hashes.append(value)
    if not hashes:
        raise ValueError("No originals found in the Mendeley archive")
    cache.write_text(json.dumps(hashes))
    print(f"Decoded {truncated} truncated originals for duplicate screening", flush=True)
    if unreadable:
        print(f"Original archive entries with no recoverable pixels ({len(unreadable)}): {unreadable}", flush=True)
    return hashes


def candidates(args):
    stage = args.stage
    stage.mkdir(exist_ok=True, parents=True)
    path = stage / "catalog.json"
    pages = json.loads(path.read_text()) if path.exists() else {}
    if args.categories:
        pages.update({str(key): value for key, value in catalog(args.categories, args.interface, args.depth, args.width).items()})
        path.write_text(json.dumps(pages, ensure_ascii=False))
    files = stage / "candidates"
    files.mkdir(exist_ok=True)

    def fetch(row):
        file = files / f"{row['id']}.jpg"
        if file.exists():
            return "cached"
        try:
            url = row["download_url"]
            content = download(url, args.interface, timeout=25, max_bytes=16_000_000)
        except (OSError, ValueError):
            try:
                content = download(row["original_url"], args.interface, timeout=30, max_bytes=16_000_000)
            except Exception:
                return "download_failed"
        try:
            with Image.open(io.BytesIO(content)) as source:
                if source.format not in {"JPEG", "PNG"} or min(source.size) < 280:
                    return "unsuitable_format_or_size"
                photo = ImageOps.exif_transpose(source).convert("RGB")
                photo.thumbnail((1440, 1440), Image.Resampling.LANCZOS)
                photo.save(file, quality=94, optimize=True)
        except (ValueError, OSError):
            return "invalid_image"
        return "downloaded"

    with ThreadPoolExecutor(max_workers=5) as pool:
        counts = Counter(pool.map(fetch, pages.values()))
    print(dict(counts), flush=True)


def sheets(args):
    stage = args.stage
    paths = sorted((stage / "candidates").glob("*.jpg"), key=lambda p: int(p.stem))
    for start in range(0, len(paths), 30):
        canvas = Image.new("RGB", (1320, 875), "#f3f3f3")
        draw = ImageDraw.Draw(canvas)
        for index, file in enumerate(paths[start:start + 30]):
            x, y = index % 6 * 220, index // 6 * 175
            with Image.open(file) as photo:
                photo.thumbnail((214, 149), Image.Resampling.LANCZOS)
                canvas.paste(photo, (x + (220 - photo.width) // 2, y + 3))
            draw.text((x + 7, y + 154), f"{start + index + 1:03d}  {file.stem}", fill="black")
        canvas.save(stage / f"sheet-{start // 30 + 1:02d}.jpg", quality=89)
    (stage / "review-index.txt").write_text("\n".join(p.stem for p in paths) + "\n")
    print(f"{len(paths)} candidate images", flush=True)


def first_publication(ids, interface):
    dates = {}
    for start in range(0, len(ids), 45):
        response = api(
            interface, pageids="|".join(ids[start:start + 45]),
            prop="imageinfo", iiprop="timestamp", iidir="newer", iilimit=1,
        )
        for page in response["query"]["pages"]:
            dates[str(page["pageid"])] = page["imageinfo"][0]["timestamp"]
    if len(dates) != len(ids):
        raise ValueError("Missing first Wikimedia file publication dates")
    return dates


def export(args):
    stage = args.stage
    pages = json.loads((stage / "catalog.json").read_text())
    ids = args.review.read_text().split()
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated review IDs")
    originals = original_hashes(args.original, stage / "original-hashes.json")
    print(f"{len(originals)} Mendeley originals hashed", flush=True)
    accepted = []
    hashes = []
    excluded = Counter()
    for ident in ids:
        path = stage / "candidates" / f"{ident}.jpg"
        hashes8 = fingerprint(path)
        original_distance = min((key ^ known).bit_count() for key in hashes8 for known in originals)
        if original_distance <= 7:
            excluded["original_phash"] += 1
            continue
        pair_distance = min(((key ^ known).bit_count() for key in hashes8 for known in hashes), default=63)
        if pair_distance <= 8:
            excluded["new_phash"] += 1
            continue
        hashes.append(hashes8[0])
        accepted.append((ident, path, hashes8[0], original_distance))
        if len(accepted) == args.count:
            break
    print(f"Eligible: {len(accepted)}, excluded: {dict(excluded)}, visually approved input: {len(ids)}", flush=True)
    if len(accepted) < args.count:
        raise ValueError("Insufficient reviewed nonduplicate photos")
    if any((args.output / "images").glob("*.jpg")):
        raise ValueError("Use an empty output image folder")
    dates = first_publication([ident for ident, *_ in accepted], args.interface)
    (args.output / "images").mkdir(exist_ok=True, parents=True)
    records = []
    for number, (ident, path, value, distance) in enumerate(accepted, 1):
        name = f"drone_{number:03d}.jpg"
        content = path.read_bytes()
        (args.output / "images" / name).write_bytes(content)
        with Image.open(path) as photo:
            width, height = photo.size
        metadata = dict(pages[ident])
        metadata["file_version_at_utc"] = metadata["published_at_utc"]
        metadata["published_at_utc"] = dates[ident]
        records.append(dict(
            filename=name, **metadata, width=width, height=height, sha256=sha256(content).hexdigest(),
            phash=f"{value:016x}", nearest_original_phash_distance=distance,
            modification="Wikimedia thumbnail when available, EXIF orientation applied, JPEG re-encoded",
        ))
    with (args.output / "sources.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, records[0])
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--interface", help="Network interface for direct source downloads on Linux")
    commands = parser.add_subparsers(dest="action", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("categories", nargs="*")
    fetch.add_argument("--depth", type=int, default=1)
    fetch.add_argument("--width", type=int, default=960, help="Requested Wikimedia image width")
    commands.add_parser("sheets")
    publish = commands.add_parser("export")
    publish.add_argument("--review", type=Path, required=True, help="Visually approved IDs, one per line")
    publish.add_argument("--original", type=Path, required=True, help="Unmodified Mendeley Database1.zip")
    publish.add_argument("--output", type=Path, required=True)
    publish.add_argument("--count", type=int, default=150)
    args = parser.parse_args()
    {"fetch": candidates, "sheets": sheets, "export": export}[args.action](args)


if __name__ == "__main__":
    main()
