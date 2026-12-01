"""DESCRIBE: direct lookup of benchmark-provided documentation of the current database.

No search, ranking or generation. Three call forms (JSON payload after the action name):

  DESCRIBE {"table": "<name>", "columns": ["<col>", ...]}     stored description / value description /
                                                             data format of each named column, with source
  DESCRIBE {"documents": true}                                documents attached to the database
  DESCRIBE {"document": "<doc_id>", "section": "<id>"[, "offset": n]}   one page of one section

Resolution is limited to the item's Standard schema (the CREATE TABLE blocks of its Standard prompt,
parse_schema). Names are matched case-insensitively; a qualified, partly qualified or unqualified table
name is accepted. Store lookup: strip quotes -> exact key -> aliases -> lowercase alias, with
the three-part alias object {"tables": {variant: table}, "columns": {table: {variant: column}},
"documents": {variant: doc_id}}. Spider nested columns are stored by full path (totals.bounces). A name that does not resolve
to a schema table/column gets "not in the provided schema"; a schema column without stored text gets
"no description available".

Caps: at most MAX_COLUMNS columns per call (more is an error), COLUMN_CAP characters per column block,
CALL_CAP characters per response; a section longer than one response is paged with an explicit
next_offset (DESCRIBE {"document", "section", "offset"}); every cut carries a visible marker.

Store file (data/describe_store/<benchmark>.json):
{"version": "describe-store-v1.1", "benchmark": "...", "databases": {"<db_id>": {
  "aliases": {"tables": {...}, "columns": {"<table>": {...}}, "documents": {...}},
  "tables": {"<table>": {"columns": {"<col>": {"column_name": str|null, "description": str|null,
                         "value_description": str|null, "data_format": str|null, "source": str}}, "group"?}},
  "documents": [{"doc_id", "title", "source", "sections": [{"section_id", "heading", "text"}]}]}}}
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path

from core.tools import Tool, ToolResult

STORE_VERSION = "describe-store-v1.1"
MAX_COLUMNS = 8
COLUMN_CAP = 2000
CALL_CAP = 6000
SECTION_PAGE_CHARS = CALL_CAP  # a section page plus its header and offset line fit in one response
COLUMN_FIELDS = (
    ("column_name", "column name"),
    ("description", "description"),
    ("value_description", "value description"),
    ("data_format", "data format"),
)
NOT_IN_SCHEMA = "not in the provided schema"
NO_DESCRIPTION = "no description available"
NO_DOCUMENTS = "No documents for this database."
FORMS_ERROR = (
    'DESCRIBE needs one JSON object: {"table": "...", "columns": ["...", ...]}, {"documents": true}, '
    'or {"document": "...", "section": "..."} (optionally with "offset")'
)


# ------------------------------------------------------------------------------------------- store


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _opt_str(v):
    return v is None or isinstance(v, str)


def validate_store(doc, benchmark):
    """Raise ValueError unless ``doc`` is a describe-store-v1 document for ``benchmark``."""
    if not isinstance(doc, dict) or doc.get("version") != STORE_VERSION:
        raise ValueError("DESCRIBE store is not " + STORE_VERSION)
    if doc.get("benchmark") != benchmark:
        raise ValueError("DESCRIBE store is for benchmark %r, not %r" % (doc.get("benchmark"), benchmark))
    dbs = doc.get("databases")
    if not isinstance(dbs, dict):
        raise ValueError("DESCRIBE store lacks a databases object")
    for db_id, db in dbs.items():
        where = "DESCRIBE store database " + repr(db_id)
        if not isinstance(db, dict) or set(db) - {"aliases", "tables", "documents"}:
            raise ValueError(where + ": unexpected shape")
        aliases = db.get("aliases") or {}
        if not isinstance(aliases, dict) or set(aliases) - {"tables", "columns", "documents"}:
            raise ValueError(where + ': aliases must be {"tables", "columns", "documents"}')
        flat = lambda m: isinstance(m, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in m.items())
        if (
            not flat(aliases.get("tables") or {})
            or not flat(aliases.get("documents") or {})
            or not (
                isinstance(aliases.get("columns") or {}, dict)
                and all(flat(m) for m in (aliases.get("columns") or {}).values())
            )
        ):
            raise ValueError(where + ": alias maps must map strings to strings")
        tables = db.get("tables") or {}
        if not isinstance(tables, dict):
            raise ValueError(where + ": tables must be an object")
        for t, trec in tables.items():
            cols = (trec or {}).get("columns") if isinstance(trec, dict) else None
            if not isinstance(cols, dict):
                raise ValueError(where + ": table %r lacks columns" % t)
            for c, crec in cols.items():
                if (
                    not isinstance(crec, dict)
                    or not isinstance(crec.get("source"), str)
                    or not all(_opt_str(crec.get(k)) for k, _ in COLUMN_FIELDS)
                    or set(crec) - {"column_name", "description", "value_description", "data_format", "source"}
                ):
                    raise ValueError(where + ": malformed column %r.%r" % (t, c))
        for a, target in (aliases.get("tables") or {}).items():
            if target not in tables:
                raise ValueError(where + ": table alias %r points to unknown table %r" % (a, target))
        for t, m in (aliases.get("columns") or {}).items():
            if t not in tables or not set(m.values()) <= set(tables[t]["columns"]):
                raise ValueError(where + ": column aliases of %r point to unknown columns" % t)
        docs = db.get("documents") or []
        if not isinstance(docs, list):
            raise ValueError(where + ": documents must be a list")
        seen = set()
        for d in docs:
            if (
                not isinstance(d, dict)
                or not all(isinstance(d.get(k), str) for k in ("doc_id", "title", "source"))
                or not isinstance(d.get("sections"), list)
                or d["doc_id"] in seen
            ):
                raise ValueError(where + ": malformed or duplicate document")
            seen.add(d["doc_id"])
            sids = set()
            for s in d["sections"]:
                if (
                    not isinstance(s, dict)
                    or not all(isinstance(s.get(k), str) for k in ("section_id", "heading", "text"))
                    or s["section_id"] in sids
                ):
                    raise ValueError(where + ": malformed or duplicate section in %r" % d["doc_id"])
                sids.add(s["section_id"])
        if not set((aliases.get("documents") or {}).values()) <= seen:
            raise ValueError(where + ": document alias points to an unknown document")
    return doc


def load_store(path, benchmark):
    """Load and validate a DESCRIBE store; return (store, sha256 of the file, recorded only)."""
    path = Path(path)
    if not path.is_file():
        raise ValueError("DESCRIBE store not found: " + str(path))
    return validate_store(json.loads(path.read_text()), benchmark), _sha(path)


# ------------------------------------------------------------------------------------------ schema

_SCHEMA_HEAD = re.compile(r"(?m)^# Schema[^\n]*\n")
_NEXT_HEAD = re.compile(r"(?m)^# ")
_CREATE = re.compile(
    r'CREATE\s+(?:TABLE|VIEW)\s+(?:IF\s+NOT\s+EXISTS\s+)?(`[^`]+`|"[^"]+"|\[[^\]]+\]|[^\s(]+)\s*\(', re.I
)
_CONSTRAINT = re.compile(
    r"(?:PRIMARY\s+KEY|FOREIGN\s+KEY|CONSTRAINT\b|UNIQUE\s*\(|CHECK\s*\(|KEY\s*\(|INDEX\s*\()", re.I
)
_COLNAME = re.compile(r'(`[^`]+`|"[^"]+"|\[[^\]]+\]|[^\s,]+)')


def unquote(name):
    """Strip surrounding backticks, double quotes, or brackets from an identifier."""
    name = name.strip()
    if len(name) >= 2 and (name[0], name[-1]) in (("`", "`"), ('"', '"'), ("[", "]")):
        return name[1:-1]
    return name


def schema_section(prompt):
    """Text of the '# Schema ...' section of a Standard prompt ('' if none)."""
    m = _SCHEMA_HEAD.search(prompt)
    if not m:
        return ""
    n = _NEXT_HEAD.search(prompt, m.end())
    return prompt[m.end() : n.start() if n else len(prompt)]


def _split_defs(body):
    parts, depth, cur = [], 0, []
    for ch in body:
        if ch in "(<":
            depth += 1
        elif ch in ")>":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def parse_schema(prompt):
    """{table name as written (unquoted): [column names]} from the CREATE TABLE blocks of the schema section."""
    text = schema_section(prompt)
    out = OrderedDict()
    pos = 0
    while True:
        m = _CREATE.search(text, pos)
        if not m:
            break
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            i += 1
        body = text[m.end() : i - 1]
        body = re.sub(r"(?m)(^|\s)--[^\n]*", r"\1", body)
        cols = []
        for part in _split_defs(body):
            part = part.strip()
            if not part or _CONSTRAINT.match(part):
                continue
            cm = _COLNAME.match(part)
            if cm:
                cols.append(unquote(cm.group(1)))
        out.setdefault(unquote(m.group(1)), [])
        out[unquote(m.group(1))] += [c for c in cols if c not in out[unquote(m.group(1))]]
        pos = i
    return out


def _norm(name):
    return unquote(str(name)).strip().lower()


def _flat(text):
    return " ".join(str(text).split()).casefold()


def _cap(text, limit):
    """Cut text to at most ``limit`` characters, marker included."""
    if len(text) <= limit:
        return text, False
    marker = f"\n... [truncated to {limit} characters]"
    return text[: max(0, limit - len(marker))] + marker, True


# -------------------------------------------------------------------------------------------- tool


class DescribeTool(Tool):
    """One item's DESCRIBE. ``db`` is the store entry of the item's database (None: nothing stored)."""

    name = "describe"

    def __init__(
        self,
        db,
        schema,
        standard_text,
        budget,
        cache=None,
        *,
        item="",
        db_id="",
        store_sha256="",
        max_columns=MAX_COLUMNS,
        column_cap=COLUMN_CAP,
        call_cap=CALL_CAP,
        page_chars=SECTION_PAGE_CHARS,
    ):
        super().__init__(budget, cache)
        db = db or {}
        self.item, self.db_id, self.store_sha256 = item, db_id, store_sha256
        self.max_columns, self.column_cap, self.call_cap, self.page_chars = (
            max_columns,
            column_cap,
            call_cap,
            page_chars,
        )
        self.schema = OrderedDict((t, list(cols)) for t, cols in schema.items())
        self.tables = db.get("tables") or {}
        aliases = db.get("aliases") or {}
        self.table_aliases = aliases.get("tables") or {}
        self.column_aliases = aliases.get("columns") or {}
        self.document_aliases = aliases.get("documents") or {}
        self.documents = OrderedDict((d["doc_id"], d) for d in (db.get("documents") or []))
        self.standard_flat = _flat(standard_text)

    def cache_input(self, tool_input):
        return f"{self.item}|{self.db_id}|{self.store_sha256}|{tool_input}"

    # ---- resolution
    def _store_table(self, name):
        """Stored table key for a name (build_store.resolve_table): exact key, alias, lowercase alias,
        case-insensitive key."""
        n = unquote(str(name).strip())
        if n in self.tables:
            return n
        for v in (n, n.lower()):
            if v in self.table_aliases:
                return self.table_aliases[v]
        for k in self.tables:
            if k.lower() == n.lower():
                return k
        return None

    def _document(self, doc_id):
        if doc_id in self.documents:
            return self.documents[doc_id]
        for v in (doc_id, doc_id.lower()):
            if v in self.document_aliases:
                return self.documents.get(self.document_aliases[v])
        return None

    def resolve_table(self, name):
        """(schema table, None) or (None, message)."""
        req = _norm(name)
        if not req:
            return None, "Table name is empty."
        cands = [t for t in self.schema if t.lower() == req]
        if not cands:
            cands = [t for t in self.schema if t.lower().endswith("." + req)]
        if not cands:
            target = self._store_table(req)
            if target is not None:
                cands = [t for t in self.schema if self._store_table(t) == target]
        if not cands:
            return None, f'Table "{unquote(str(name))}" is {NOT_IN_SCHEMA}.'
        if len(cands) > 1:
            return None, (
                f'Table "{unquote(str(name))}" matches several tables in the provided schema '
                f'({", ".join(cands)}); use the full name.'
            )
        return cands[0], None

    def resolve_column(self, table, name):
        cols = {c.lower(): c for c in self.schema[table]}
        req = _norm(name)
        if req in cols:
            return cols[req]
        head, _, rest = req.partition(".")
        if rest and head in cols:  # nested field of a schema column (BigQuery STRUCT)
            return cols[head] + "." + unquote(str(name)).strip().split(".", 1)[1]
        return None

    def _stored(self, table, column):
        target = self._store_table(table)
        if target is None:
            return None
        cols = self.tables[target]["columns"]
        if column in cols:  # build_store.resolve_column
            return cols[column]
        key = (self.column_aliases.get(target) or {}).get(column.lower())
        if key is None:
            key = next((c for c in cols if c.lower() == column.lower()), None)
        return None if key is None else cols[key]

    def _passage(self, text, **fields):
        return dict(fields, chars=len(text), in_standard_input=bool(text.strip()) and _flat(text) in self.standard_flat)

    # ---- forms
    def _columns(self, obj):
        table_req, cols = obj.get("table"), obj.get("columns")
        if (
            not isinstance(table_req, str)
            or not isinstance(cols, list)
            or not cols
            or not all(isinstance(c, str) and c.strip() for c in cols)
        ):
            return ToolResult(
                None, error='DESCRIBE table form needs "table" (string) and "columns" ' "(nonempty list of strings)"
            )
        if len(cols) > self.max_columns:
            return ToolResult(
                None, error=f"DESCRIBE accepts at most {self.max_columns} columns per call " f"({len(cols)} given)"
            )
        table, msg = self.resolve_table(table_req)
        rows = []
        if table is None:
            return ToolResult(
                msg,
                meta={
                    "form": "columns",
                    "table": None,
                    "requested_table": table_req,
                    "requested_columns": cols,
                    "resolved": [],
                    "passages": [],
                    "raw_payload": {"output": msg, "error": None, "columns": []},
                },
            )
        blocks, passages = [], []
        for req in cols:
            col = self.resolve_column(table, req)
            if col is None:
                blocks.append(f"{table}.{unquote(req)}: {NOT_IN_SCHEMA}")
                rows.append({"requested": req, "column": None, "status": "not_in_schema"})
                continue
            rec = self._stored(table, col)
            fields = [(k, label, rec.get(k)) for k, label in COLUMN_FIELDS] if rec else []
            fields = [(k, label, v) for k, label, v in fields if isinstance(v, str) and v.strip()]
            if not fields:
                blocks.append(f"{table}.{col}: {NO_DESCRIPTION}")
                rows.append(
                    {"requested": req, "column": col, "status": "no_description", "source": (rec or {}).get("source")}
                )
                continue
            lines = (
                [f"{table}.{col}"]
                + [f"  {label}: {v.strip()}" for _, label, v in fields]
                + [f'  source: {rec["source"]}']
            )
            block, cut = _cap("\n".join(lines), self.column_cap)
            blocks.append(block)
            rows.append(
                {
                    "requested": req,
                    "column": col,
                    "status": "described",
                    "source": rec["source"],
                    "column_truncated": cut,
                    "fields": {k: v for k, _, v in fields},
                }
            )
            passages += [
                dict(
                    self._passage(v, kind="column_field", table=table, column=col, field=k, source=rec["source"]),
                    block_index=len(blocks) - 1,
                )
                for k, _, v in fields
            ]
        full = "\n\n".join(blocks)
        text, call_cut = _cap(full, self.call_cap)
        for p in passages:
            v = next(r for r in rows if r.get("column") == p["column"] and r["status"] == "described")["fields"][
                p["field"]
            ]
            p["delivered_in_full"] = v.strip() in text
            del p["block_index"]
        return ToolResult(
            text,
            meta={
                "form": "columns",
                "table": table,
                "requested_table": table_req,
                "requested_columns": cols,
                "resolved": rows,
                "passages": passages,
                "characters_truncated": call_cut or any(r.get("column_truncated") for r in rows),
                "call_truncated": call_cut,
                "untruncated_chars": len(full),
                "raw_payload": {"output": text, "error": None, "columns": rows},
            },
        )

    def _document_list(self):
        if not self.documents:
            return ToolResult(
                NO_DOCUMENTS,
                meta={
                    "form": "documents",
                    "documents": [],
                    "passages": [],
                    "raw_payload": {"output": NO_DOCUMENTS, "error": None},
                },
            )
        lines, passages = ["Documents for this database:"], []
        for d in self.documents.values():
            lines.append(f'- [{d["doc_id"]}] {d["title"]} (source: {d["source"]})')
            for s in d["sections"]:
                lines.append(f'    [{s["section_id"]}] {s["heading"]}')
            passages.append(self._passage(d["title"], kind="document_title", doc_id=d["doc_id"], source=d["source"]))
        full = "\n".join(lines)
        text, cut = _cap(full, self.call_cap)
        return ToolResult(
            text,
            meta={
                "form": "documents",
                "documents": list(self.documents),
                "passages": passages,
                "characters_truncated": cut,
                "untruncated_chars": len(full),
                "raw_payload": {"output": text, "error": None},
            },
        )

    def _section(self, obj):
        doc_id, sid, offset = obj.get("document"), obj.get("section"), obj.get("offset", 0)
        if not isinstance(doc_id, str) or not isinstance(sid, str) or type(offset) is not int or offset < 0:
            return ToolResult(
                None,
                error='DESCRIBE section form needs "document" and "section" strings and an '
                'optional nonnegative integer "offset"',
            )
        doc = self._document(doc_id)
        if doc is None:
            msg = NO_DOCUMENTS if not self.documents else f'No document "{doc_id}" for this database.'
            return ToolResult(
                msg,
                meta={
                    "form": "section",
                    "document": doc_id,
                    "section": sid,
                    "passages": [],
                    "raw_payload": {"output": msg, "error": None},
                },
            )
        sec = next((s for s in doc["sections"] if s["section_id"] == sid), None)
        if sec is None:
            msg = f'No section "{sid}" in document "{doc_id}".'
            return ToolResult(
                msg,
                meta={
                    "form": "section",
                    "document": doc_id,
                    "section": sid,
                    "passages": [],
                    "raw_payload": {"output": msg, "error": None},
                },
            )
        body = sec["text"]
        if offset > len(body):
            return ToolResult(None, error=f"offset {offset} is beyond the end of the section ({len(body)} characters)")
        doc_id = doc["doc_id"]
        head = f'[{doc_id} / {sid}] {doc["title"]} - {sec["heading"]} (source: {doc["source"]})\n'
        foot_max = len(
            f"\n[offset={len(body)}; end={len(body)}; next_offset={len(body)}; "
            f"section length={len(body)} characters]"
        )
        room = max(1, min(self.page_chars, self.call_cap) - len(head) - foot_max)
        end = min(offset + room, len(body))
        more = end < len(body)
        page = body[offset:end]
        text = (
            head + page + f'\n[offset={offset}; end={end}; next_offset={end if more else "none"}; '
            f"section length={len(body)} characters]"
        )
        passages = [
            dict(
                self._passage(
                    page,
                    kind="section_page",
                    doc_id=doc_id,
                    section_id=sid,
                    source=doc["source"],
                    offset=offset,
                    end=end,
                ),
                section_in_standard_input=bool(body.strip()) and _flat(body) in self.standard_flat,
            )
        ]
        return ToolResult(
            text,
            meta={
                "form": "section",
                "document": doc_id,
                "section": sid,
                "offset": offset,
                "end": end,
                "next_offset": end if more else None,
                "characters_truncated": offset > 0 or more,
                "passages": passages,
                "raw_payload": {"output": text, "error": None, "section_chars": len(body)},
            },
        )

    def _invoke(self, tool_input):
        try:
            obj = json.loads(tool_input.strip())
        except (ValueError, AttributeError):
            return ToolResult(None, error=FORMS_ERROR)
        if not isinstance(obj, dict):
            return ToolResult(None, error=FORMS_ERROR)
        keys = set(obj)
        if keys == {"table", "columns"}:
            result = self._columns(obj)
        elif keys == {"documents"} and obj["documents"] is True:
            result = self._document_list()
        elif keys in ({"document", "section"}, {"document", "section", "offset"}):
            result = self._section(obj)
        else:
            return ToolResult(None, error=FORMS_ERROR)
        if not self.capture_raw:
            result.meta.pop("raw_payload", None)
        return result


def make_describe_tool(store_doc, store_sha256, item, db_id, standard_prompt, budget, cache):
    """DescribeTool for one item: its database's store entry and its Standard schema."""
    return DescribeTool(
        (store_doc.get("databases") or {}).get(db_id),
        parse_schema(standard_prompt),
        standard_prompt,
        budget,
        cache,
        item=item,
        db_id=db_id,
        store_sha256=store_sha256,
    )
