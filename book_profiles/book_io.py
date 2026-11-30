"""Read text and FB2 inputs without relying on names for model predictions."""

import hashlib
import zipfile
from pathlib import Path
from lxml import etree

MAX_BYTES = 64 * 1024 * 1024


def fb2_text(raw):
    root = etree.fromstring(
        raw, etree.XMLParser(resolve_entities=False, no_network=True, recover=False)
    )
    namespace = etree.QName(root).namespace
    if namespace != "http://www.gribuser.ru/xml/fictionbook/2.0":
        raise ValueError("Unsupported FB2 namespace")
    ns = {"f": namespace}
    paragraphs = []
    for body in root.findall("f:body", ns):
        if body.get("name", "").lower() in {"notes", "comments", "footnotes"}:
            continue
        for e in body.xpath(".//f:p | .//f:v", namespaces=ns):
            if any(
                (
                    etree.QName(a).localname in {"title", "epigraph", "annotation"}
                    for a in e.iterancestors()
                )
            ):
                continue
            text = " ".join("".join(e.itertext()).split())
            if text:
                paragraphs.append(text)
    if not paragraphs:
        raise ValueError("No main-body paragraphs found")
    return "\n\n".join(paragraphs)


def read_book(path, encoding="utf-8-sig"):
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Input exceeds 64 MiB")
    member = None
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            files = [
                i for i in z.infolist() if i.filename.lower().endswith(".fb2") and (not i.is_dir())
            ]
            if len(files) != 1:
                raise ValueError("Archive must contain exactly one FB2")
            if files[0].file_size > MAX_BYTES:
                raise ValueError("FB2 exceeds 64 MiB")
            member = files[0].filename
            raw = z.read(files[0])
        text = fb2_text(raw)
        note = "FB2 metadata, titles, epigraphs and named notes excluded; embedded ads/afterwords may remain"
    elif path.suffix.lower() == ".fb2":
        raw = path.read_bytes()
        text = fb2_text(raw)
        note = "FB2 metadata, titles, epigraphs and named notes excluded; embedded ads/afterwords may remain"
    elif path.suffix.lower() == ".txt":
        raw = path.read_bytes()
        text = raw.decode(encoding)
        note = "TXT body used as supplied; bibliographic headers are not automatically inferred"
    else:
        raise ValueError("Supported inputs: .txt, .fb2, .fb2.zip")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return (
        text,
        dict(
            path=str(path.resolve()),
            archive_member=member,
            source_sha256=hashlib.sha256(raw).hexdigest(),
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            extraction_note=note,
            newline_normalization="CRLF and CR converted to LF; offsets refer to normalized extracted text",
        ),
    )
