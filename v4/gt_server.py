"""
Ground-truth labelling server (doc v4 section 8, step 1: 10-15 hand-labelled buildings).

  python gt_server.py        then open  http://127.0.0.1:8766/v4/label_tool.html

Serves the facade_analysis folder read-only and accepts POST /save?key=IMG_0688/B1 -> v4/gt/IMG_0688__B1.json
Only listens on 127.0.0.1.
"""
import os, json, http.server, urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(ROOT, "v4", "gt")
os.makedirs(GT, exist_ok=True)
FB = os.path.join(ROOT, "v5", "feedback")
os.makedirs(FB, exist_ok=True)


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/matlabel":
            # v5 materials page: {"id": "<key>|<module>|<k>", "name": "二丁掛"} -> v5/material_labels.json
            n = int(self.headers.get("Content-Length", 0))
            d = json.loads(self.rfile.read(n).decode("utf-8"))
            p = os.path.join(ROOT, "v5", "material_labels.json")
            L = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
            if d.get("name"):
                L[d["id"]] = d["name"]
            else:
                L.pop(d.get("id"), None)
            json.dump(L, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"n": len(L)}).encode()); return
        if u.path not in ("/save", "/feedback"):
            self.send_error(404); return
        key = urllib.parse.parse_qs(u.query).get("key", [""])[0]
        if not key or ".." in key or "\\" in key:
            self.send_error(400); return
        n = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(n).decode("utf-8"))
        if u.path == "/feedback":
            # v5 report: per-module right / wrong + note; wrong modules go to the GT to-label list
            p = os.path.join(FB, key.replace("/", "__") + ".json")
            json.dump(data, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            todo_p = os.path.join(ROOT, "v5", "gt_todo.json")
            todo = json.load(open(todo_p, encoding="utf-8")) if os.path.exists(todo_p) else {}
            wrong = [m for m, v in (data.get("modules") or {}).items() if v.get("verdict") == "wrong"]
            if wrong:
                todo[key] = {"modules": wrong, "notes": {m: data["modules"][m].get("note", "") for m in wrong}}
            else:
                todo.pop(key, None)
            json.dump(todo, open(todo_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"saved": p, "todo": len(todo)}).encode()); return
        p = os.path.join(GT, key.replace("/", "__") + ".json")
        json.dump(data, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"saved": p}).encode())

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/matlabel":
            p = os.path.join(ROOT, "v5", "material_labels.json")
            body = open(p, "rb").read() if os.path.exists(p) else b"{}"
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(body); return
        if u.path in ("/gt", "/feedback"):
            key = urllib.parse.parse_qs(u.query).get("key", [""])[0]
            p = os.path.join(GT if u.path == "/gt" else FB, key.replace("/", "__") + ".json")
            body = open(p, "rb").read() if os.path.exists(p) else b"null"
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(body); return
        return super().do_GET()


if __name__ == "__main__":
    print("open http://127.0.0.1:8766/v4/label_tool.html  (Ctrl+C to stop); labels go to", GT)
    http.server.ThreadingHTTPServer(("127.0.0.1", 8766), H).serve_forever()
