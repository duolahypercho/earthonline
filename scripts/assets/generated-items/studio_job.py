"""Tripo Studio jobs through the signed-in Codex CLI. Codex only makes the MCP calls; this file moves the bytes.
  studio_job.py grant ITEM          ask for one upload link per view, then upload views/ITEM/{front,left,right,back}.png
  studio_job.py make ITEM FACES     start one multiview model (HD v3.5, detailed mesh, 8K, PBR, light removed)
  studio_job.py wait ITEM           read the task state once
  studio_job.py export ITEM SIZE    ask for a GLB export
  studio_job.py fetch ITEM          download the finished export to raw/ITEM/ITEM.glb
Links and keys stay in state/ITEM.json and are never printed."""
import json, os, re, subprocess, sys, time, hashlib, urllib.request
R = os.environ.get("ITEMS_ROOT") or os.getcwd(); cmd, item = sys.argv[1:3]
assert re.fullmatch(r"[a-z0-9_]+", item); SP = f"{R}/state/{item}.json"; os.makedirs(f"{R}/state", exist_ok=True); os.makedirs(f"{R}/raw/{item}", exist_ok=True)
S = json.load(open(SP)) if os.path.exists(SP) else {}
def save(): json.dump(S, open(SP, "w"), indent=1); os.chmod(SP, 0o600)
def hide(o):
    if isinstance(o, dict): return {k: hide(v) for k, v in o.items()}
    if isinstance(o, list): return [hide(v) for v in o]
    return "<hidden>" if isinstance(o, str) and (len(o) > 80 or "://" in o) else o
def codex(prompt, tag, limit=600):
    p = f"{R}/logs/{item}_{tag}.jsonl"
    with open(p, "w") as f: rc = subprocess.run(["codex", "exec", "--json", "-s", "read-only", "--skip-git-repo-check", "Use only the `tripo-studio` MCP server, never the `tripo` server. No shell commands. Make exactly the calls listed and nothing else; if a call fails, stop and report the error, do not retry.\n" + prompt], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.PIPE, text=True, timeout=limit)
    os.chmod(p, 0o600); out = []
    for l in open(p):
        try: e = json.loads(l)
        except ValueError: continue
        it = e.get("item", {})
        if e.get("type") == "item.completed" and it.get("type") == "mcp_tool_call":
            r = it.get("result") or {}; d = r.get("structured_content") or r.get("structuredContent")
            if not d:
                for c in r.get("content", []):
                    try: d = json.loads(c.get("text", "")); break
                    except ValueError: d = {"text": c.get("text")}
            out.append((it.get("server"), it.get("tool"), it.get("arguments"), d, it.get("error")))
    for o in out: print(o[1], json.dumps(hide(o[3]))[:1800], o[4] or "")
    assert all(o[0] == "tripo-studio" for o in out), "wrong server"
    if rc.returncode or not out: print("codex rc", rc.returncode, rc.stderr[-400:])
    return out
def find(o, *keys):
    if isinstance(o, dict):
        for k in keys:
            if isinstance(o.get(k), (str, dict)) and o[k]: return o[k]
        o = list(o.values())
    if isinstance(o, list):
        for v in o:
            r = find(v, *keys)
            if r: return r
def walk(o):
    if isinstance(o, dict):
        if any(k in o for k in ("export_id", "id")): yield o
        o = list(o.values())
    if isinstance(o, list):
        for v in o: yield from walk(v)
VIEWS = ("front", "left", "right", "back")
if cmd == "grant":
    fs = {v: f"{R}/views/{item}/{v}.png" for v in VIEWS}; sz = {v: os.path.getsize(p) for v, p in fs.items()}
    out = codex("\n".join(f"{i+1}. tripo_create_image_upload_grant with content_type image/png and size_bytes {sz[v]}" for i, v in enumerate(VIEWS)), "grant"); S["grants"] = {}
    for a in out:
        v = next((v for v in VIEWS if v not in S["grants"] and sz[v] == (a[2] or {}).get("size_bytes")), None)
        if v and a[3]: S["grants"][v] = a[3]
    S["sha256"] = {v: hashlib.sha256(open(p, "rb").read()).hexdigest() for v, p in fs.items()}; save(); print("grants", sorted(S["grants"]))
    for v, g in S["grants"].items():
        url = find(g, "upload_url", "uploadUrl", "url", "presigned_url"); hd = find(g, "headers", "required_headers", "upload_headers") or {"Content-Type": "image/png"}
        rq = urllib.request.Request(url, data=open(fs[v], "rb").read(), method=(find(g, "method", "http_method") or "PUT"), headers=hd if isinstance(hd, dict) else {}); print(v, "upload", urllib.request.urlopen(rq, timeout=120).status)
        S.setdefault("keys", {})[v] = find(g, "image_key", "object_key", "resource_key", "key", "image_id")
    save(); print("keys", sorted(S["keys"]))
if cmd == "make":
    k = S["keys"]; S["idem"] = S.get("idem") or f"item-{item}-{int(time.time())}"; save()
    S["settings"] = dict(family="hd", model_version="v3.5-20261108", face_limit=int(sys.argv[3]), geometry_quality="detailed", texture=True, pbr=True, delight=True, texture_quality="extreme"); S["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = codex("1. tripo_multiview_to_model with exactly these arguments: " + json.dumps(dict(S["settings"], idempotency_key=S["idem"], **k)), "make"); S["task"] = find([o[3] for o in out], "task_id", "taskId", "id"); save(); print("task saved", bool(S["task"]))
if cmd == "wait":
    out = codex(f"1. tripo_get_model_task with task_id {S['task']}", "wait"); d = find([o[3] for o in out], "task") or {}; m = (d.get("model_ids") or [None])[0]; S["status"] = d.get("status"); S["model"] = m or S.get("model"); S["last"] = out[-1][3] if out else None; save(); print("STATUS", S["status"], "model saved", bool(m)); sys.exit(0 if m else 3 if S["status"] in ("submit", "accept", "running", "queued", "processing", "pending") else 1)
if cmd == "export":
    out = codex("1. tripo_export_model with " + json.dumps(dict(source_model_id=S["model"], idempotency_key=S["idem"] + "-glb", format="glb", texture_size=int(sys.argv[3]), pack_uv=False)), "export"); S["export"] = find([o[3] for o in out], "task_id", "id"); save()
if cmd == "fetch":
    # an export has its own id, listed under the model it came from; the export call only returns a task id
    out = codex(f"1. tripo_get_model_task with task_id {S['export']}\n2. tripo_list_model_exports, filtered to model {S['model']} if the tool has such an argument, else with its default arguments", "exports")
    rows = [r for o in out if o[1] == "tripo_list_model_exports" for r in walk(o[3]) if S["model"] in json.dumps(r) or S["export"] in json.dumps(r)]
    ids = [r.get("export_id") or r.get("id") for r in rows if r.get("export_id") or r.get("id")]
    if not ids: print("no export listed yet"); sys.exit(3)
    out = codex(f"1. tripo_get_model_export with export_id {ids[0]}", "fetch"); u = find([o[3] for o in out], "download_url", "downloadUrl", "url")
    if not u: sys.exit(3)
    if u:
        # plain curl under its own name; the signed link goes in on stdin so it never shows in a log or process list
        p = f"{R}/raw/{item}/{item}.glb"; assert '"' not in u and "\n" not in u
        subprocess.run(["curl", "-sS", "--fail", "--max-time", "600", "-K", "-"], input=f'url = "{u}"\noutput = "{p}"\n', text=True, check=True); print("SAVED", p, os.path.getsize(p), hashlib.sha256(open(p, "rb").read()).hexdigest())
