#!/usr/bin/env python3
"""Download BFCL Live, BFCL multi-turn, and ToolRet into bench/data/*.jsonl (real public files only)."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "bench" / "data"
HF = "https://huggingface.co"
UA = "agent-tool-search-benchmark/0.2 (research eval; +https://github.com/aryanputta/agent-tool-search)"


def get(url: str, dest: Path | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    print(f"  GET {url}", flush=True)
    with urllib.request.urlopen(req, timeout=120) as r:
        blob = r.read()
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
        print(f"    -> {dest} ({len(blob)} bytes)", flush=True)
    return blob


def jsonl_load(blob: bytes):
    rows = []
    for line in blob.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def user_text(question) -> str:
    if isinstance(question, str):
        return question
    if isinstance(question, list):
        parts = []
        for turn in question:
            if isinstance(turn, list):
                for msg in turn:
                    if isinstance(msg, dict) and msg.get("role") in (None, "user"):
                        parts.append(str(msg.get("content", "")))
            elif isinstance(turn, dict):
                parts.append(str(turn.get("content", "")))
            else:
                parts.append(str(turn))
        return " ".join(p for p in parts if p)
    return str(question)


def flatten_fn(fn: dict) -> dict:
    name = fn.get("name") or fn.get("function") or "unknown"
    ns, short = ("tool", name)
    if isinstance(name, str) and "." in name:
        ns, short = name.split(".", 1)
    desc = fn.get("description") or ""
    params = []
    raw_p = fn.get("parameters") or {}
    props = {}
    if isinstance(raw_p, dict):
        props = raw_p.get("properties") or {}
        if not props and "name" in raw_p:
            props = {raw_p.get("name", "arg"): raw_p}
    if isinstance(props, dict):
        for pn, spec in props.items():
            if not isinstance(spec, dict):
                spec = {"description": str(spec)}
            params.append(
                {
                    "name": pn,
                    "type": spec.get("type") or "string",
                    "description": spec.get("description") or "",
                    "required": pn in (raw_p.get("required") or []) if isinstance(raw_p, dict) else False,
                }
            )
    return {
        "id": name,
        "namespace": ns,
        "name": short,
        "description": desc,
        "params": params,
        "tags": [ns],
    }


def fetch_bfcl(out_dir: Path) -> tuple[int, int]:
    files = [
        "BFCL_v3_live_simple.json",
        "BFCL_v3_live_multiple.json",
        "BFCL_v3_live_parallel.json",
        "BFCL_v3_live_parallel_multiple.json",
    ]
    answers = {}
    for f in files:
        url = (
            f"{HF}/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
            f"possible_answer/{f}"
        )
        try:
            blob = get(url)
            for row in jsonl_load(blob):
                rid = row.get("id")
                answers[rid] = row
        except Exception as e:
            print(f"    possible_answer skip {ans_name}: {e}", flush=True)

    tools = {}
    queries = []
    for f in files:
        url = f"{HF}/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/{f}"
        try:
            blob = get(url)
        except Exception as e:
            print(f"    FAIL {f}: {e}", flush=True)
            continue
        for row in jsonl_load(blob):
            fns = row.get("function") or []
            if isinstance(fns, dict):
                fns = [fns]
            ids = []
            for fn in fns:
                if not isinstance(fn, dict):
                    continue
                rec = flatten_fn(fn)
                tools[rec["id"]] = rec
                ids.append(rec["id"])
            q = user_text(row.get("question"))
            if not q:
                continue
            gold = []
            ans = answers.get(row.get("id"))
            if ans:
                # possible_answer: list of {func_name: {arg: [...]}}
                pa = ans.get("ground_truth") or ans.get("possible_answer") or ans
                if isinstance(pa, list):
                    for item in pa:
                        if isinstance(item, dict):
                            gold.extend(item.keys())
                        elif isinstance(item, str):
                            gold.append(item)
                elif isinstance(pa, dict):
                    gold.extend(pa.keys())
            if not gold:
                # simple: the listed function is the target
                if f.endswith("live_simple.json") and ids:
                    gold = [ids[0]]
                elif ids:
                    gold = [ids[0]]
            queries.append({"query": q, "relevant": gold, "id": row.get("id")})

    tpath = out_dir / "bfcl_live.tools.jsonl"
    qpath = out_dir / "bfcl_live.queries.jsonl"
    with tpath.open("w") as w:
        for rec in tools.values():
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with qpath.open("w") as w:
        for rec in queries:
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  BFCL Live: {len(tools)} functions, {len(queries)} requests -> {tpath.name}", flush=True)
    return len(tools), len(queries)


def parquet_to_records(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        import subprocess

        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "numpy>=2", "pyarrow"]
        )
        import site

        if hasattr(site, "getusersitepackages"):
            user_site = site.getusersitepackages()
            if user_site and user_site not in sys.path:
                sys.path.append(user_site)
        import pyarrow.parquet as pq
    table = pq.read_table(path)
    return table.to_pylist()


def fetch_toolret(out_dir: Path) -> tuple[int, int]:
    api = "https://huggingface.co/api/datasets/mangopy/ToolRet-Tools/tree/main"
    blob = get(api)
    listing = json.loads(blob.decode())
    tool_parquets = []
    for entry in listing:
        if entry.get("type") == "directory":
            sub = json.loads(
                get(f"{api}/{entry['path']}").decode()
            )
            for e in sub:
                p = e.get("path") or ""
                if p.endswith(".parquet"):
                    tool_parquets.append(p)

    tools = {}
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for rel in tool_parquets:
        url = f"{HF}/datasets/mangopy/ToolRet-Tools/resolve/main/{rel}"
        dest = raw_dir / rel.replace("/", "__")
        if not dest.exists():
            get(url, dest)
        for rec in parquet_to_records(dest):
            tid = rec.get("id") or rec.get("tool_id")
            doc = rec.get("documentation") or rec.get("doc") or rec.get("text") or ""
            if isinstance(doc, dict):
                doc_obj = doc
                desc_parts = []
                for k in ("name", "description", "functionality", "domain", "api_call"):
                    if doc.get(k):
                        desc_parts.append(str(doc[k]))
                text = " ".join(desc_parts) if desc_parts else json.dumps(doc, ensure_ascii=False)
                name = str(doc.get("name") or tid)
                params = []
                args = doc.get("parameters") or doc.get("api_arguments") or {}
                if isinstance(args, dict):
                    for pn, spec in args.items():
                        if isinstance(spec, dict):
                            params.append(
                                {
                                    "name": str(pn),
                                    "type": str(spec.get("type") or "string"),
                                    "description": str(spec.get("description") or ""),
                                    "required": False,
                                }
                            )
                        else:
                            params.append(
                                {"name": str(pn), "type": "string", "description": str(spec), "required": False}
                            )
                elif isinstance(args, list):
                    for a in args:
                        if isinstance(a, dict):
                            params.append(
                                {
                                    "name": str(a.get("name") or a.get("arg") or "arg"),
                                    "type": str(a.get("type") or "string"),
                                    "description": str(a.get("description") or ""),
                                    "required": False,
                                }
                            )
                        else:
                            params.append(
                                {"name": str(a), "type": "string", "description": "", "required": False}
                            )
            else:
                text = str(doc)
                name = str(tid)
                params = []
                try:
                    doc_obj = json.loads(text) if text.lstrip().startswith("{") else {}
                except json.JSONDecodeError:
                    doc_obj = {}
                if isinstance(doc_obj, dict) and doc_obj:
                    name = str(doc_obj.get("name") or name)
                    extra = []
                    for k in ("description", "functionality", "domain", "api_call"):
                        if doc_obj.get(k):
                            extra.append(str(doc_obj[k]))
                    if extra:
                        text = " ".join(extra)
                    args = doc_obj.get("parameters") or doc_obj.get("api_arguments") or {}
                    if isinstance(args, dict) and args.get("properties"):
                        args = args["properties"]
                    if isinstance(args, dict):
                        for pn, spec in args.items():
                            if pn in ("type", "properties", "required"):
                                continue
                            if isinstance(spec, dict):
                                params.append(
                                    {
                                        "name": str(pn),
                                        "type": str(spec.get("type") or "string"),
                                        "description": str(spec.get("description") or ""),
                                        "required": False,
                                    }
                                )
            ns = str(tid).split("_")[0] if tid else "tool"
            tools[str(tid)] = {
                "id": str(tid),
                "namespace": ns,
                "name": str(name)[:180],
                "description": text[:4000],
                "params": params[:24],
                "tags": [ns],
            }

    q_api = "https://huggingface.co/api/datasets/mangopy/ToolRet-Queries/tree/main"
    listing = json.loads(get(q_api).decode())
    queries = []
    for entry in listing:
        if entry.get("type") != "directory":
            continue
        sub = json.loads(get(f"{q_api}/{entry['path']}").decode())
        for e in sub:
            p = e.get("path") or ""
            if not p.endswith(".parquet"):
                continue
            dest = raw_dir / ("q_" + p.replace("/", "__"))
            if not dest.exists():
                get(f"{HF}/datasets/mangopy/ToolRet-Queries/resolve/main/{p}", dest)
            for rec in parquet_to_records(dest):
                q = rec.get("query") or rec.get("text") or ""
                labels = rec.get("labels") or rec.get("label") or []
                if isinstance(labels, str):
                    try:
                        labels = json.loads(labels)
                    except json.JSONDecodeError:
                        labels = [labels]
                rel = []
                if isinstance(labels, list):
                    for item in labels:
                        if isinstance(item, dict):
                            rid = item.get("id") or item.get("tool_id")
                            if rid:
                                rel.append(str(rid))
                        else:
                            rel.append(str(item))
                if q and rel:
                    queries.append({"query": q, "relevant": rel, "id": rec.get("id")})

    tpath = out_dir / "toolret.tools.jsonl"
    qpath = out_dir / "toolret.queries.jsonl"
    with tpath.open("w") as w:
        for rec in tools.values():
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with qpath.open("w") as w:
        for rec in queries:
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  ToolRet: {len(tools)} tools, {len(queries)} queries -> {tpath.name}", flush=True)
    return len(tools), len(queries)


FUNC_DOC_NS = {
    "gorilla_file_system.json": "GorillaFileSystem",
    "math_api.json": "MathAPI",
    "message_api.json": "MessageAPI",
    "posting_api.json": "TwitterAPI",
    "ticket_api.json": "TicketAPI",
    "trading_bot.json": "TradingBot",
    "travel_booking.json": "TravelAPI",
    "vehicle_control.json": "VehicleControlAPI",
}


def parse_call_name(call) -> str | None:
    if not isinstance(call, str):
        return None
    name = call.strip()
    if "(" in name:
        name = name.split("(", 1)[0]
    name = name.strip()
    return name or None


def fetch_bfcl_multiturn(out_dir: Path) -> tuple[int, int]:
    """Download BFCL v3 multi-turn base + func docs + possible_answer (real files)."""
    tools: dict[str, dict] = {}
    for fname, ns in FUNC_DOC_NS.items():
        url = (
            f"{HF}/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
            f"multi_turn_func_doc/{fname}"
        )
        blob = get(url)
        for row in jsonl_load(blob):
            rec = flatten_fn(row)
            rec["namespace"] = ns
            rec["name"] = rec["name"]
            rec["id"] = f"{ns}.{rec['name']}"
            rec["tags"] = [ns]
            tools[rec["id"]] = rec

    ans_url = (
        f"{HF}/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
        f"possible_answer/BFCL_v3_multi_turn_base.json"
    )
    answers = {}
    for row in jsonl_load(get(ans_url)):
        answers[row.get("id")] = row

    src_url = (
        f"{HF}/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
        f"BFCL_v3_multi_turn_base.json"
    )
    trajs = []
    for row in jsonl_load(get(src_url)):
        rid = row.get("id")
        involved = row.get("involved_classes") or []
        questions = row.get("question") or []
        gt = (answers.get(rid) or {}).get("ground_truth") or []
        turns = []
        for i, turn in enumerate(questions):
            q = user_text(turn)
            if not q:
                continue
            gold_calls = []
            if isinstance(gt, list) and i < len(gt):
                cell = gt[i]
                if isinstance(cell, list):
                    gold_calls = [parse_call_name(c) for c in cell]
                elif isinstance(cell, str):
                    gold_calls = [parse_call_name(cell)]
            gold_calls = [c for c in gold_calls if c]
            relevant = []
            for fn in gold_calls:
                qualified = None
                for cls in involved:
                    cand = f"{cls}.{fn}"
                    if cand in tools:
                        qualified = cand
                        break
                if qualified is None:
                    hits = [tid for tid in tools if tid.endswith("." + fn)]
                    if len(hits) == 1:
                        qualified = hits[0]
                if qualified:
                    relevant.append(qualified)
                else:
                    relevant.append(fn)
            turns.append({"query": q, "relevant": relevant})
        if turns:
            trajs.append({"id": rid, "turns": turns, "involved_classes": involved})

    tpath = out_dir / "bfcl_multiturn.tools.jsonl"
    qpath = out_dir / "bfcl_multiturn.trajectories.jsonl"
    with tpath.open("w") as w:
        for rec in tools.values():
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with qpath.open("w") as w:
        for rec in trajs:
            w.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n_turns = sum(len(t["turns"]) for t in trajs)
    print(
        f"  BFCL multi-turn base: {len(tools)} tools, {len(trajs)} trajectories, {n_turns} turns -> {tpath.name}",
        flush=True,
    )
    return len(tools), len(trajs)


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    print("fetching real public datasets into", DATA)
    errors = []
    try:
        fetch_bfcl(DATA)
    except Exception as e:
        errors.append(f"BFCL: {e}")
        print("BFCL FAILED:", e, file=sys.stderr)
    try:
        fetch_bfcl_multiturn(DATA)
    except Exception as e:
        errors.append(f"BFCL multi-turn: {e}")
        print("BFCL multi-turn FAILED:", e, file=sys.stderr)
    try:
        fetch_toolret(DATA)
    except Exception as e:
        errors.append(f"ToolRet: {e}")
        print("ToolRet FAILED:", e, file=sys.stderr)
    if errors:
        print("errors:", "; ".join(errors))
        return 1 if len(errors) == len(["BFCL", "BFCL multi-turn", "ToolRet"]) else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
