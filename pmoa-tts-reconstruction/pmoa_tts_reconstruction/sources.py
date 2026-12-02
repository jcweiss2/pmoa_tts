"""PMC source texts: pinned article versions, body.txt / aux.txt rendering, checksum verification and cache.

Tier E and L identifiers point into two texts per article, rebuilt here from PMC JATS XML exactly as the extractor
that produced the annotations' source offsets rendered them: body.txt (the main <body>) and aux.txt (text outside the
body, view pmoa-aux-view/1.0). The pinned XML version is downloaded from the public PMC Article Datasets on AWS
(s3://pmc-oa-opendata; PMC OAI-PMH for the few articles absent from it), and a text is kept only if its SHA-256
equals its pin in reconstruction/nd_article_sources.parquet. Verified texts are cached under
<cache>/sources/<PMCnn>/<PMCID>/, so a second run downloads nothing. Only public data is requested, with a generic
User-Agent.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .decoder import LFS_POINTER_PREFIX, ReconstructionError, _sha256, _sha256_file

SOURCES_FORMAT = "pmoa-tts-hash-sources/1.0"
AUX_VIEW = "pmoa-aux-view/1.0"
BUCKET_URL = "https://pmc-oa-opendata.s3.amazonaws.com"
OAI_URL = "https://pmc.ncbi.nlm.nih.gov/api/oai/v1/mh/"
OAI_NS = "http://www.openarchives.org/OAI/2.0/"


def _log(verbose: bool, message: str) -> None:
    if verbose:
        print(f"[pmoa-tts] {message}", file=sys.stderr, flush=True)


# ===================================================================================================== source texts
# body.txt / aux.txt exactly as extract_pmc_case_reports.py 1.0.0 (BodyRenderer, parse_article) and the auxiliary
# view pmoa-aux-view/1.0 render them from PMC JATS XML; the case-section and metadata steps of the extractor do
# not change the body text and are omitted.

BLOCK_TAGS = frozenset({
    "body", "sec", "title", "subtitle", "label", "p", "list", "list-item",
    "def-list", "def-item", "term", "def", "disp-quote", "statement", "verse-group",
    "verse-line", "boxed-text", "fig", "fig-group", "caption", "table-wrap",
    "table-wrap-group", "table", "thead", "tbody", "tfoot", "tr", "td", "th",
    "table-wrap-foot", "fn", "fn-group", "disp-formula", "disp-formula-group",
    "preformat", "code", "speech", "speaker",
})
SKIP_TAGS = frozenset({
    "ref-list", "supplementary-material", "inline-supplementary-material",
    "sub-article", "response", "sec-meta", "graphic", "inline-graphic", "media",
})
AUX_SECTIONS: Tuple[Tuple[str, str], ...] = (
    ("title", "./*[local-name()='front']/*[local-name()='article-meta']/*[local-name()='title-group']"),
    ("abstract", "./*[local-name()='front']/*[local-name()='article-meta']/*[local-name()='abstract' or local-name()='trans-abstract']"),
    ("keywords", "./*[local-name()='front']/*[local-name()='article-meta']/*[local-name()='kwd-group']"),
    ("author_notes", "./*[local-name()='front']/*[local-name()='article-meta']/*[local-name()='author-notes']"),
    ("permissions", "./*[local-name()='front']/*[local-name()='article-meta']/*[local-name()='permissions']"),
    ("front_notes", "./*[local-name()='front']/*[local-name()='article-meta']/*[local-name()='funding-group'] | "
                    "./*[local-name()='front']/*[local-name()='notes']"),
    ("supplementary", "./*[local-name()='body']//*[local-name()='supplementary-material' or "
                      "local-name()='inline-supplementary-material']"),
    ("floats", "./*[local-name()='floats-group']"),
    ("back", "./*[local-name()='back']"),
    ("sub_article", ".//*[local-name()='sub-article' or local-name()='response']"
                    "[not(ancestor::*[local-name()='sub-article' or local-name()='response'])]"),
)


class SourceError(Exception):
    """An XML version does not yield the pinned text (or cannot be parsed)."""


def _etree():
    from lxml import etree
    return etree


def _local_name(node) -> str:
    return _etree().QName(node).localname if isinstance(node.tag, str) else ""


def _normalized_text(node) -> str:
    return "" if node is None else " ".join("".join(node.itertext()).split())


def _parse_article(raw: bytes, pmcid: str):
    """The single JATS <article> of a PMC XML file or OAI-PMH response, with the extractor's checks."""
    etree = _etree()
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False,
                             recover=False, remove_comments=True, remove_pis=True)
    try:
        root = etree.fromstring(raw, parser=parser)
    except etree.XMLSyntaxError as exc:
        raise SourceError(f"invalid_xml: {exc}") from exc
    if any(isinstance(node, etree._Entity) for node in root.iter()):
        raise SourceError("unresolved_entity: XML contains unresolved entity references")
    oai_identifier = None
    if _local_name(root) == "OAI-PMH":
        ns = {"oai": OAI_NS}
        errors = root.findall("oai:error", namespaces=ns)
        if errors:
            raise SourceError("oai_error: " + "; ".join(f"{e.get('code')}: {_normalized_text(e)}" for e in errors))
        record = root.find("oai:GetRecord/oai:record", namespaces=ns)
        if record is None:
            raise SourceError("missing_record")
        header = record.find("oai:header", namespaces=ns)
        if header is not None:
            if header.get("status") == "deleted":
                raise SourceError("deleted_record")
            oai_identifier = header.findtext("oai:identifier", namespaces=ns)
            if oai_identifier != f"oai:pubmedcentral.nih.gov:{pmcid[3:]}":
                raise SourceError(f"pmcid_mismatch: {oai_identifier}")
        metadata = record.find("oai:metadata", namespaces=ns)
        candidates = [] if metadata is None else metadata.xpath(".//*[local-name()='article']")
    elif _local_name(root) == "article":
        candidates = [root]
    else:
        candidates = root.xpath(".//*[local-name()='article']")
    candidates = [node for node in candidates
                  if not any(_local_name(parent) == "article" for parent in node.iterancestors())]
    if len(candidates) != 1:
        raise SourceError(f"article_count: {len(candidates)}")
    article = candidates[0]
    ids = article.xpath("./*[local-name()='front']/*[local-name()='article-meta']/*[local-name()='article-id']")
    pmc_values = [_normalized_text(node) for node in ids if node.get("pub-id-type") in {"pmc", "pmcid"}]
    if pmc_values:
        if pmcid not in {v.upper() if v.upper().startswith("PMC") else "PMC" + v for v in pmc_values}:
            raise SourceError(f"pmcid_mismatch: {sorted(pmc_values)}")
    elif not oai_identifier:
        raise SourceError("missing_pmcid")
    return article


class _Renderer:
    """The extractor's BodyRenderer: inline text kept, whitespace collapsed, blocks separated by two LF."""

    def __init__(self):
        self.characters: List[str] = []
        self.pending_space = False

    def text(self, value: Optional[str]) -> None:
        for character in value or "":
            if character.isspace():
                self.pending_space = True
            else:
                if self.pending_space and self.characters and not self.characters[-1].isspace():
                    self.characters.append(" ")
                self.characters.append(character)
                self.pending_space = False

    def boundary(self) -> None:
        self.pending_space = False
        if self.characters and self.characters[-1] != "\n":
            self.characters.extend(["\n", "\n"])

    def visit(self, node) -> None:
        tag = _local_name(node)
        if not tag or tag in SKIP_TAGS:
            return
        if tag in BLOCK_TAGS:
            self.boundary()
        if tag in {"break", "hr"}:
            self.boundary()
        elif tag in {"alternatives", "block-alternatives"}:
            children = [child for child in node if _local_name(child) not in SKIP_TAGS]
            if children:
                self.visit(next((child for child in children if _local_name(child) == "tex-math"), children[0]))
        else:
            self.text(node.text)
            for child in node:
                self.visit(child)
                self.text(child.tail)
        if tag in BLOCK_TAGS:
            self.boundary()


def render_body(raw: bytes, pmcid: str) -> str:
    """body.txt: the rendered main <body> of the article."""
    article = _parse_article(raw, pmcid)
    bodies = [child for child in article if _local_name(child) == "body"]
    if len(bodies) != 1:
        raise SourceError("body_unavailable")
    renderer = _Renderer()
    renderer.visit(bodies[0])
    text = "".join(renderer.characters).rstrip()
    if not text:
        raise SourceError("empty_body")
    return text


def render_aux(raw: bytes, pmcid: str) -> str:
    """aux.txt (pmoa-aux-view/1.0): text outside the main <body>, section by section in a fixed order."""
    article = _parse_article(raw, pmcid)
    renderer = _Renderer()
    for name, xpath in AUX_SECTIONS:
        for element in article.xpath(xpath):
            renderer.boundary()
            if name == "keywords":                     # <kwd> is inline for the body renderer: one block each
                for child in element:
                    renderer.boundary()
                    renderer.visit(child)
                    renderer.boundary()
            elif _local_name(element) in SKIP_TAGS:    # skipped inside body.txt on purpose; rendered here
                renderer.text(element.text)
                for child in element:
                    renderer.visit(child)
                    renderer.text(child.tail)
            else:
                renderer.visit(element)
            renderer.boundary()
    return "".join(renderer.characters).rstrip()


# ===================================================================================================== retrieval

_WORKER: Dict[str, Any] = {}


class _NetworkError(Exception):
    pass


def _group(pmcid: str) -> str:
    return "PMC%d" % (int(pmcid[3:]) // 1_000_000)


def _pins(row: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{"body": pin, "aux": pin} of one row of the source table (an article may have none, one or both)."""
    pins = {}
    src = row.get("source") or {}
    if src.get("sha256"):
        pins["body"] = {"file": "body.txt", "sha256": src["sha256"], "n_chars": src.get("n_chars"),
                        "xml_sha256": src.get("xml_sha256"), "version": src.get("pmc_article_version")}
    aux = row.get("aux_view") or {}
    if aux.get("sha256"):
        if aux.get("view") != AUX_VIEW:
            raise ReconstructionError(f"{row['case_report_id']}: unsupported auxiliary view {aux.get('view')!r}")
        pins["aux"] = {"file": "aux.txt", "sha256": aux["sha256"], "n_chars": aux.get("n_chars"),
                       "xml_sha256": aux.get("xml_sha256"), "version": None}
    return pins


def _get(url: str, attempts: int = 5):
    """GET with retries on network errors, 429 and 5xx; returns the response (any other status) or raises."""
    import requests
    if _WORKER.get("pid") != os.getpid():                # one connection pool per process (never shared by fork)
        _WORKER.update(pid=os.getpid(), session=requests.Session())
        from . import __version__
        _WORKER["session"].headers["User-Agent"] = f"pmoa-tts-reconstruct/{__version__}"
    last = None
    for k in range(attempts):
        try:
            r = _WORKER["session"].get(url, timeout=(20, 180))
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
                time.sleep(min(30, 2 ** k))
                continue
            return r
        except requests.RequestException as exc:
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(min(30, 2 ** k))
    raise _NetworkError(f"no usable response from {url}: {last}")


def _s3_versions(pmcid: str) -> List[int]:
    r = _get(f"{BUCKET_URL}/?list-type=2&prefix={pmcid}.&delimiter=/")
    if r.status_code != 200:
        raise _NetworkError(f"S3 listing for {pmcid}: HTTP {r.status_code}")
    return sorted(int(v) for p, v in re.findall(r"<Prefix>(PMC\d+)\.(\d+)/</Prefix>", r.text) if p == pmcid)


def _s3_xml(pmcid: str, version: int) -> Optional[bytes]:
    """XML bytes of one article version (transfer checked against S3's MD5 ETag); None if it does not exist."""
    r = _get(f"{BUCKET_URL}/{pmcid}.{version}/{pmcid}.{version}.xml")
    if r.status_code in (403, 404):
        return None
    if r.status_code != 200:
        raise _NetworkError(f"S3 XML {pmcid}.{version}: HTTP {r.status_code}")
    etag = (r.headers.get("ETag") or "").strip('"')
    if re.fullmatch(r"[0-9a-f]{32}", etag) and hashlib.md5(r.content).hexdigest() != etag:
        raise _NetworkError(f"S3 XML {pmcid}.{version}: MD5 does not match the ETag (transfer corrupted)")
    return r.content


def _render(view: str, raw: bytes, pmcid: str) -> bytes:
    return (render_body(raw, pmcid) if view == "body" else render_aux(raw, pmcid)).encode("utf-8")


def _verified(path: Path, sha256: str) -> bool:
    return path.is_file() and _sha256_file(path) == sha256


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _prepare_article(task: Tuple[str, Dict[str, Dict[str, Any]], str]) -> Dict[str, Any]:
    """Fetch the pinned XML of one article from S3 and write each text whose SHA-256 equals its pin.

    The pinned version is fetched first; if the pinned XML SHA-256 is not found, every S3 version is tried. When no
    version has the pinned XML bytes, a version whose rendered text has the pinned SHA-256 is accepted (the XML
    changed, the text did not). A text that differs is never written."""
    pmcid, pins, root = task
    folder = Path(root) / _group(pmcid) / pmcid
    res: Dict[str, Any] = {"pmcid": pmcid, "views": {}}
    try:
        todo = {}
        for view, pin in pins.items():
            if _verified(folder / pin["file"], pin["sha256"]):
                res["views"][view] = "cached"
            else:
                todo[view] = pin
        fetched: Dict[int, bytes] = {}

        def fetch(v: int) -> None:
            if v not in fetched:
                raw = _s3_xml(pmcid, v)
                if raw is not None:
                    fetched[v] = raw

        needed = {p["xml_sha256"] for p in todo.values() if p["xml_sha256"]}
        unpinned = any(not p["xml_sha256"] for p in todo.values())
        have = lambda: {_sha256(b) for b in fetched.values()}             # noqa: E731
        for v in sorted({p["version"] for p in todo.values() if p["version"]}):
            fetch(v)
        if todo and (unpinned or not needed <= have()):
            versions = _s3_versions(pmcid)
            if not versions and not fetched:
                res["status"] = "not_in_pmc_s3"
                return res
            for v in versions:                                            # ascending; stop once all are found
                if not unpinned and needed <= have():
                    break
                fetch(v)
        for view, pin in todo.items():
            by_sha = [v for v, raw in sorted(fetched.items()) if _sha256(raw) == pin["xml_sha256"]]
            outcome = None
            if by_sha:
                data = _render(view, fetched[by_sha[0]], pmcid)
                outcome = "pinned_xml" if _sha256(data) == pin["sha256"] else "extraction_mismatch"
            else:
                for v, raw in sorted(fetched.items(), reverse=True):
                    try:
                        data = _render(view, raw, pmcid)
                    except Exception:                                     # an unparsable version is not a match
                        continue
                    if _sha256(data) == pin["sha256"]:
                        outcome = "xml_differs_text_verified"
                        break
                if outcome is None:
                    outcome = "source_version_mismatch" if fetched else "not_in_pmc_s3"
            if outcome in ("pinned_xml", "xml_differs_text_verified"):
                _write(folder / pin["file"], data)
            res["views"][view] = outcome
        bad = [o for o in res["views"].values() if o in ("extraction_mismatch", "source_version_mismatch",
                                                          "not_in_pmc_s3")]
        res["status"] = bad[0] if bad else "ok"
    except _NetworkError as exc:
        res["status"], res["error"] = "network_error", str(exc)
    except Exception as exc:                                              # reported, never hidden
        res["status"], res["error"] = "error", f"{type(exc).__name__}: {exc}"
    return res


def _oai_peak_hours() -> bool:
    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        now = datetime.now(ZoneInfo("America/New_York"))
        return now.weekday() < 5 and 5 <= now.hour < 21
    except Exception:
        return True


def _oai_fallback(tasks: List[Tuple[str, Dict[str, Dict[str, Any]], str]], results: Dict[str, Dict[str, Any]]) -> None:
    """Articles absent from S3: PMC OAI-PMH, serially (<= 1 request/s); text accepted only if its SHA-256 matches.
    PMC asks that jobs of more than 100 requests run at weekends or 21:00-05:00 US Eastern on weekdays."""
    if len(tasks) > 100 and _oai_peak_hours():
        for pmcid, _, _ in tasks:
            results[pmcid]["status"] = "oai_deferred_peak_hours"
        return
    for pmcid, pins, root in tasks:
        res = results[pmcid]
        time.sleep(1.0)
        try:
            r = _get(f"{OAI_URL}?verb=GetRecord&identifier=oai:pubmedcentral.nih.gov:{pmcid[3:]}&metadataPrefix=pmc")
        except _NetworkError as exc:
            res["status"], res["error"] = "oai_unavailable", str(exc)
            continue
        if r.status_code != 200:
            res["status"], res["error"] = "oai_unavailable", f"HTTP {r.status_code}"
            continue
        ok = True
        for view, pin in pins.items():
            if res["views"].get(view) in ("cached", "pinned_xml", "xml_differs_text_verified"):
                continue
            try:
                data = _render(view, r.content, pmcid)
            except Exception:
                data = b""
            if _sha256(data) == pin["sha256"]:
                _write(Path(root) / _group(pmcid) / pmcid / pin["file"], data)
                res["views"][view] = "oai_text_verified"
            else:
                res["views"][view] = "source_version_mismatch"
                ok = False
        res["status"] = "ok" if ok else "source_version_mismatch"


def prepare_sources(pins: Dict[str, Dict[str, Any]], pmcids: Sequence[str], cache: Path, workers: int = 16,
                    verbose: bool = True) -> Dict[str, Any]:
    """Make <cache>/<PMCnn>/<PMCID>/body.txt|aux.txt hold the pinned text of every listed article (downloading only
    what is missing or differs). Raises ReconstructionError, after trying every article, if any text is missing."""
    t0 = time.time()
    tasks, cached, unpinned = [], 0, 0
    for pmcid in sorted(set(pmcids), key=lambda p: int(p[3:])):
        p = _pins(pins[pmcid])
        if not p:                                        # every event of the article is a lookup string (tier D)
            unpinned += 1
        elif all(_verified(cache / _group(pmcid) / pmcid / pin["file"], pin["sha256"]) for pin in p.values()):
            cached += 1
        else:
            tasks.append((pmcid, p, str(cache)))
    _log(verbose, f"source texts: {cached} articles already cached, {len(tasks)} to download from PMC")
    if tasks:
        try:
            import lxml.etree  # noqa: F401
            import requests  # noqa: F401
        except ImportError as exc:
            raise ReconstructionError(f"rebuilding the source texts needs lxml and requests "
                                      f"(pip install lxml requests): {exc}") from exc
    results: Dict[str, Dict[str, Any]] = {}
    if tasks and workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for k, res in enumerate(pool.map(_prepare_article, tasks, chunksize=8), 1):
                results[res["pmcid"]] = res
                if k % 5000 == 0:
                    _log(verbose, f"  {k}/{len(tasks)} articles ({time.time() - t0:.0f} s)")
    else:
        for task in tasks:
            results[task[0]] = _prepare_article(task)
    oai = [t for t in tasks if results[t[0]]["status"] == "not_in_pmc_s3"]
    if oai:
        _log(verbose, f"  {len(oai)} articles are not in the PMC S3 bucket: PMC OAI-PMH, one request per second")
        _oai_fallback(oai, results)
    outcomes: Dict[str, int] = {}
    for res in results.values():
        for view, outcome in res["views"].items():
            outcomes[f"{view}:{outcome}"] = outcomes.get(f"{view}:{outcome}", 0) + 1
    failed = {p: r for p, r in results.items() if r["status"] != "ok"}
    report = {"articles": len(set(pmcids)), "articles_with_source_pins": len(set(pmcids)) - unpinned,
              "cached": cached, "downloaded": len(tasks) - len(failed), "failed": len(failed),
              "oai_requests": len(oai), "outcomes": dict(sorted(outcomes.items())), "seconds": round(time.time() - t0, 1)}
    _log(verbose, f"source texts: {report['articles_with_source_pins'] - len(failed)}/"
                  f"{report['articles_with_source_pins']} articles verified ({report['seconds']} s)")
    if failed:
        examples = "; ".join(f"{p}: {r['status']} {r.get('error', '')}".strip() for p, r in list(failed.items())[:10])
        raise ReconstructionError(f"{len(failed)} article(s) could not be rebuilt from PMC (re-run to retry; verified "
                                  f"texts stay cached): {examples}")
    return report


def _source_text(cache: Path, pmcid: str, pin: Dict[str, Any]) -> str:
    data = (cache / _group(pmcid) / pmcid / pin["file"]).read_bytes()
    if _sha256(data) != pin["sha256"]:
        raise ReconstructionError(f"{pmcid}/{pin['file']}: SHA-256 differs from the pin")
    text = data.decode("utf-8")
    if pin["n_chars"] is not None and len(text) != pin["n_chars"]:
        raise ReconstructionError(f"{pmcid}/{pin['file']}: {len(text)} characters, pin says {pin['n_chars']}")
    return text


def _read_sources(path, release_id: str) -> Dict[str, Dict[str, Any]]:
    """Source pins by PMCID from nd_article_sources.parquet, after checking from its metadata that it is the source
    table of the release ``release_id``."""
    import pyarrow.parquet as pq
    with open(path, "rb") as stream:
        if stream.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
            raise ReconstructionError(f"{path} is a Git LFS pointer, not the source table: fetch it with git-lfs")
    try:
        table = pq.read_table(str(path))
    except Exception as exc:                                              # not a Parquet file
        raise ReconstructionError(f"{path} is not the source table of this release ({exc})") from exc
    meta = json.loads((table.schema.metadata or {}).get(b"pmoa_hash_release", b"{}"))
    if meta.get("format") != SOURCES_FORMAT or meta.get("candidate_id") != release_id:
        raise ReconstructionError(f"{path} is not the source table of this release")
    return {row["case_report_id"]: row for row in table.to_pylist()}
