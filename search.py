"""Voice search for new recurring characters. Triggered by jobs/_voice-search.json.
Writes audio/out/_search/: results.json (public Fish voices, merged + ranked), <id>_<lang>.mp3 test lines, pitch.json (median F0 Hz)."""
import json, traceback
from pathlib import Path
import numpy as np, requests, soundfile as sf
import engine as E

def f0(wav, sr):
    try:
        import parselmouth
        p = parselmouth.Sound(wav.astype("float64"), sr).to_pitch(pitch_floor=60, pitch_ceiling=600)
        v = p.selected_array["frequency"]; v = v[v > 0]
        return round(float(np.median(v)), 1) if len(v) else None
    except Exception:
        return None

def run(cfg_path, out):
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")); out.mkdir(parents=True, exist_ok=True)
    H = {"Authorization": f"Bearer {E.fish_key()}"}
    seen, log = {}, []
    for q in cfg.get("queries", []):
        params = {"page_size": cfg.get("page_size", 20), "sort_by": "task_count", **q}
        try:
            r = requests.get("https://api.fish.audio/model", params=params, headers=H, timeout=60)
            log.append({"q": q, "status": r.status_code, **({} if r.ok else {"err": r.text[:300]})})
            if not r.ok: continue
            for it in r.json().get("items", []):
                i = it.get("_id") or it.get("id")
                if i and i not in seen:
                    seen[i] = {"id": i, "title": it.get("title"), "tags": it.get("tags"), "languages": it.get("languages"),
                               "task_count": it.get("task_count"), "like_count": it.get("like_count"),
                               "desc": (it.get("description") or "")[:200], "q": q}
        except Exception as ex:
            log.append({"q": q, "err": str(ex)[:200]})
    items = sorted(seen.values(), key=lambda x: -(x["task_count"] or 0))
    (out / "results.json").write_text(json.dumps({"log": log, "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
    ids = cfg.get("test_ids", []) + [x["id"] for x in items if x["id"] not in cfg.get("skip_ids", [])][: cfg.get("test_top", 0)]
    pitch = {}
    for i in dict.fromkeys(ids):
        for lang, text in cfg.get("test_lines", {}).items():
            try:
                sr, wav = E.fish_tts(text, reference_id=i)
                sf.write(str(out / f"{i}_{lang}.mp3"), wav, sr, format="MP3")
                pitch[f"{i}_{lang}"] = {"f0": f0(wav, sr), "sec": round(len(wav) / sr, 2)}
            except Exception as ex:
                pitch[f"{i}_{lang}"] = {"err": str(ex)[:200]}
    (out / "pitch.json").write_text(json.dumps(pitch, indent=1), encoding="utf-8")
    print("search: voices", len(items), "tested", len(pitch))
