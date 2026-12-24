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

def quality(wav, sr):
    """noise_db = loud frames minus quiet frames (higher = cleaner); formant = mean F2+F3 (higher = smaller/younger voice)."""
    try:
        import parselmouth
        w = np.asarray(wav, dtype="float64"); n = int(sr * 0.03); r = np.array([np.sqrt(np.mean(w[i:i + n] ** 2) + 1e-12) for i in range(0, len(w) - n, n)])
        fm = parselmouth.Sound(w, sr).to_formant_burg(maximum_formant=6000); t = np.arange(0.05, len(w) / sr - 0.05, 0.02)
        q = [np.nanmedian([fm.get_value_at_time(k, x) for x in t]) for k in (2, 3)]
        return {"noise_db": round(20 * np.log10(np.percentile(r, 90) / np.percentile(r, 5)), 1), "formant": round(float(np.mean(q)))}
    except Exception as ex:
        return {"qerr": str(ex)[:80]}

_ASR = None
def asr(path, lang):
    """what a listener would hear: speech-to-text of the test line (cfg "asr": true)."""
    global _ASR
    try:
        if _ASR is None:
            import subprocess, sys
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper"], check=True)
            from faster_whisper import WhisperModel
            _ASR = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
        return "".join(x.text for x in _ASR.transcribe(str(path), language=lang, beam_size=1)[0]).strip()
    except Exception as ex:
        return "ERR " + str(ex)[:80]

def run(cfg_path, out):
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")); out.mkdir(parents=True, exist_ok=True)
    for proj in cfg.get("check", []):      # {"check": ["<job>"]}: speech-to-text of every finished line -> out/_search/heard-<job>.json (no Fish cost)
        import csv
        d = out.parent / proj
        rows = [{"no": r["no"], "who": r["character"], "text": r["text"], "sec": r["seconds"], "file": r["file"], "f0": f0(*sf.read(str(d / "lines" / r["file"]))), "heard": asr(d / "lines" / r["file"], proj.rsplit("-", 1)[-1])}
                for r in csv.DictReader(open(d / "index.csv", encoding="utf-8")) if r["file"]]
        (out / f"heard-{proj}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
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
                pitch[f"{i}_{lang}"] = {"f0": f0(wav, sr), "sec": round(len(wav) / sr, 2), **quality(wav, sr)}
                if cfg.get("asr"): pitch[f"{i}_{lang}"]["heard"] = asr(out / f"{i}_{lang}.mp3", lang)
            except Exception as ex:
                pitch[f"{i}_{lang}"] = {"err": str(ex)[:200]}
    (out / "pitch.json").write_text(json.dumps(pitch, indent=1), encoding="utf-8")
    print("search: voices", len(items), "tested", len(pitch))
