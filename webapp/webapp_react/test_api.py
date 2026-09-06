"""Pruebas de humo de la API (requiere el servidor arrancado). Uso: python test_api.py [--port N] [--judge <mp4>] [--skip-judge]"""
import argparse, json, sys, time
from pathlib import Path
import requests

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=int((HERE / ".test_port").read_text().strip()) if (HERE / ".test_port").is_file() else 8000)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--judge", default=r"C:\Users\x518636\AppData\Local\Temp\fencingly_review\repo\AbandonedSaneCrow.mp4")
ap.add_argument("--skip-judge", action="store_true")
ap.add_argument("--out", default=str(HERE / "test_results.json"))
a = ap.parse_args()
B = f"http://{a.host}:{a.port}"
R: dict = {}


def check(name, fn):
    t0 = time.time()
    try:
        info = fn()
        R[name] = {"ok": True, "s": round(time.time() - t0, 2), "info": info}
        print(f"[OK]   {name:38s} {R[name]['s']:6.2f}s  {str(info)[:160]}")
    except Exception as e:  # noqa: BLE001
        R[name] = {"ok": False, "s": round(time.time() - t0, 2), "error": repr(e)}
        print(f"[FAIL] {name:38s} {R[name]['s']:6.2f}s  {e!r}")


def get(path, **kw):
    r = requests.get(B + path, timeout=kw.pop("timeout", 300), **kw)
    return r


for _ in range(60):
    try:
        requests.get(B + "/api/health", timeout=2); break
    except Exception:
        time.sleep(1)


def t_version():
    r = get("/api/version"); r.raise_for_status(); j = r.json()
    assert j["manifest"]["n_clips"] > 0 and j["data_until"] and "loaded" in j["model"]
    return {"data_until": j["data_until"]["label"], "n_clips": j["manifest"]["n_clips"], "model_loaded": j["model"]["loaded"], "processed": j["processed"]["n_ok"]}


def t_fencers():
    r = get("/api/fencers?q=kief"); r.raise_for_status(); j = r.json()
    assert any("Kiefer" in x["name"] for x in j["results"]), j
    return j["results"][:3]


def t_profile():
    r = get("/api/fencers/Lee Kiefer/profile"); r.raise_for_status(); j = r.json()
    assert j["name"] == "Lee Kiefer" and j["profile"] and j["profile"]["summary"]["touches"] > 0
    return {"touches": j["profile"]["summary"]["touches"], "bouts": j["profile"]["summary"]["n_bouts"], "win": j["profile"]["summary"]["touch_win_pct"], "fie": bool(j.get("fie")),
            "pct_keys": len(j["profile"]["percentiles"]), "video_n": j.get("video_n_clips")}


def t_profile_cached():
    r = get("/api/fencers/lee kiefer/profile"); r.raise_for_status(); return {"name": r.json()["name"]}


def t_clips():
    r = get("/api/fencers/Alice Volpi/clips?limit=50"); r.raise_for_status(); j = r.json()
    assert j["n_total"] > 0 and j["clips"] and "video_url" in j["clips"][0]
    loc = [c for c in j["clips"] if c["local"]]
    return {"n_total": j["n_total"], "n_local_in_page": len(loc), "first": j["clips"][0]["clip_id"], "url": (loc[0]["video_url"] if loc else j["clips"][0]["video_url"])}


def t_media():
    r = get("/api/fencers/Alice Volpi/clips?limit=400&only_local=true"); j = r.json()
    if not j["clips"]:
        return "sin videos locales"
    url = j["clips"][0]["video_url"]
    r = requests.get(B + url, headers={"Range": "bytes=0-1023"}, timeout=30)
    assert r.status_code in (200, 206), r.status_code
    return {"status": r.status_code, "bytes": len(r.content), "url": url}


def t_video():
    r = get("/api/fencers/Alice Volpi/video"); r.raise_for_status(); j = r.json()
    return {"n": j["n_clips_video"], "available": j["available"], "files": j["files"], "profile": bool(j["profile"]), "notes": j["notes"]}


def t_files():
    r = get("/api/fencers/Alice Volpi/video"); f = r.json()["files"]
    out = {}
    for k, u in f.items():
        if u:
            rr = get(u); out[k] = (rr.status_code, rr.headers.get("content-type"), len(rr.content))
    return out


def t_taxonomy():
    r = get("/api/taxonomy"); r.raise_for_status(); j = r.json()
    assert j["n"] > 0 and j["points"] and j["clusters"]
    return {"n": j["n"], "clusters": [(c["name"][:30], c["n"]) for c in j["clusters"]]}


def t_matchup():
    r = get("/api/matchup?a=Lee Kiefer&b=Alice Volpi"); r.raise_for_status(); j = r.json()
    assert j["a"] == "Lee Kiefer" and j["b"] == "Alice Volpi" and "direct" in j and "compare" in j
    return {"direct_bouts": j["direct"]["n_bouts"], "wins": (j["direct"]["wins_a"], j["direct"]["wins_b"]), "touches": (j["direct"]["touches_a"], j["direct"]["touches_b"]),
            "compare_rows": len(j["compare"]["table"]), "common": len(j.get("common_opponents", [])), "source": j["source"]}


def t_card():
    r = get("/api/fencers/Alice Volpi/card.pdf"); r.raise_for_status()
    assert r.headers["content-type"].startswith("application/pdf") and r.content[:4] == b"%PDF"
    return {"bytes": len(r.content), "fallback": r.headers.get("x-fallback")}


def t_card_new():
    r = get("/api/fencers/Lee Kiefer/card.pdf", timeout=900); r.raise_for_status()
    assert r.content[:4] == b"%PDF"
    return {"bytes": len(r.content), "fallback": r.headers.get("x-fallback"), "err": r.headers.get("x-dossier-error")}


def t_summary():
    r = get("/api/data/summary"); r.raise_for_status(); j = r.json()
    return {"keys": sorted(j.keys())}


def t_model():
    r = get("/api/model"); r.raise_for_status(); j = r.json()
    return {"loaded": j["loaded"], "n_params": j["n_params"], "meta_keys": sorted(j["meta"].keys())[:8]}


def t_bundle_upload():
    p = Path(r"C:\Users\x518636\AppData\Local\Temp\fencingly_review\work\nb4\model_bundle.zip")
    with open(p, "rb") as f:
        r = requests.post(B + "/api/bundle", files={"file": (p.name, f, "application/zip")}, timeout=120)
    r.raise_for_status(); j = r.json(); assert j["loaded"]
    return {"loaded": j["loaded"], "bundle": j["bundle"][-60:]}


def t_404():
    r = get("/api/nope"); assert r.status_code == 404 and "error" in r.json(); return r.json()


def t_bad_fencer():
    r = get("/api/fencers/zzzzqqq/profile"); assert r.status_code == 404, r.status_code; return r.json()


def t_index():
    r = get("/"); assert r.status_code == 200
    return {"content-type": r.headers.get("content-type"), "is_react": ("<div id=\"root\"" in r.text), "len": len(r.text)}


def t_spa_route():
    r = get("/tiradores/Lee%20Kiefer"); assert r.status_code == 200
    return {"is_react": ("<div id=\"root\"" in r.text)}


def t_judge():
    p = Path(a.judge)
    with open(p, "rb") as f:
        r = requests.post(B + "/api/judge", files={"file": (p.name, f, "video/mp4")}, timeout=900)
    r.raise_for_status(); j = r.json()
    assert j.get("ok"), j
    return {"decision": j["decision"], "p_right": round(j["p_right"], 3), "luces": j["luces"], "reglas": j["reglas"], "elapsed": j["elapsed_s"],
            "att_n": (j["attention"] or {}).get("n"), "frame": bool(j["frame_png"]), "n_frames": len(j["frames_png"])}


check("GET /api/version", t_version)
check("GET /api/fencers?q=kief", t_fencers)
check("GET /api/fencers/Lee Kiefer/profile", t_profile)
check("GET profile (cache, lower)", t_profile_cached)
check("GET /api/fencers/Alice Volpi/clips", t_clips)
check("GET /media/<clip>.mp4 (range)", t_media)
check("GET /api/fencers/Alice Volpi/video", t_video)
check("GET /files/*", t_files)
check("GET /api/taxonomy", t_taxonomy)
check("GET /api/matchup", t_matchup)
check("GET card.pdf (existente)", t_card)
check("GET card.pdf (nuevo: Lee Kiefer)", t_card_new)
check("GET /api/data/summary", t_summary)
check("GET /api/model", t_model)
check("POST /api/bundle", t_bundle_upload)
check("GET /api/nope -> 404 JSON", t_404)
check("GET profile inexistente -> 404", t_bad_fencer)
check("GET / (index compilado)", t_index)
check("GET /tiradores/... (SPA)", t_spa_route)
if not a.skip_judge:
    check("POST /api/judge (1 clip)", t_judge)
Path(a.out).write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
n_ok = sum(1 for v in R.values() if v["ok"]); print(f"\n{n_ok}/{len(R)} OK -> {a.out}")
sys.exit(0 if n_ok == len(R) else 1)
