"""Generate Fufu Kindy voice lines with Fish Audio. Runs in GitHub Actions.
Reads jobs/<project>.txt (per-character script), writes audio/out/<project>/ (mp3 per line + index.csv).
Lines are cached by hash of (voice id, model, tagged text, post settings): unchanged lines cost nothing."""
import csv, hashlib, json, sys, traceback
from pathlib import Path
import soundfile as sf
import engine as E

ROOT = Path(__file__).resolve().parent
AUDIO = ROOT / "audio"
CACHE = AUDIO / "cache"

def to_mp3(wav, sr, dst):
    sf.write(str(dst), wav, sr, format="MP3")

def run(job):
    eng = E.Engine()
    project = job.stem
    script = job.read_text(encoding="utf-8")
    lines, warnings = eng.parser.parse(script)
    out = AUDIO / "out" / project
    (out / "lines").mkdir(parents=True, exist_ok=True)
    for old in (out / "lines").glob("*.mp3"):
        old.unlink()
    CACHE.mkdir(parents=True, exist_ok=True)
    rows, made, errors = [], 0, []
    for ln in lines:
        c = eng.chars.get(ln.character, {}) if ln.known else {}
        if not ln.known:
            warnings.append(f"#{ln.index} {ln.name}: unknown character")
        tag = eng.fish_tag(ln.emotion, ln.raw_emotion, ln.cues)
        spoken = eng.apply_pronounce(ln.text)
        key = hashlib.sha1(json.dumps([c.get("fish_id"), c.get("fish_model") or E.fish_model(), f"{tag} {spoken}".strip(), c.get("post", {})], ensure_ascii=False).encode()).hexdigest()[:20]
        cf = CACHE / f"{key}.mp3"
        if not cf.exists():
            try:
                sr, wav = eng.synth_fish(ln.text, ln.character, ln.emotion, ln.cues, raw=ln.raw_emotion)
                to_mp3(wav, sr, cf); made += 1
            except Exception as ex:  # keep going: one bad line must not lose the rest
                errors.append(f"#{ln.index} {ln.name}: {str(ex)[:200]}")
                rows.append([ln.index, ln.name, ln.raw_emotion or "-", ln.text, "", 0, key]); continue
        fname = f"{ln.index:03d}_{E.safe_name(ln.name)}_{ln.emotion or 'none'}.mp3"
        (out / "lines" / fname).write_bytes(cf.read_bytes())
        secs = round(sf.info(str(cf)).duration, 2)
        rows.append([ln.index, ln.name, ln.raw_emotion or "-", ln.text, fname, secs, key])
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["no", "character", "emotion", "text", "file", "seconds", "hash"]); w.writerows(rows)
    (out / "status.json").write_text(json.dumps({"project": project, "lines": len(lines), "generated": made, "cached": len(lines) - made - len(errors), "errors": errors, "warnings": warnings, "model": E.fish_model()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(project, "lines", len(lines), "generated", made, "errors", len(errors))
    return not errors

if __name__ == "__main__":
    ok = True
    sj = ROOT / "jobs" / "_voice-search.json"
    if sj.exists():
        try:
            import search; search.run(sj, AUDIO / "out" / "_search")
        except Exception:
            traceback.print_exc()
    for job in sorted((ROOT / "jobs").glob("*.txt")):
        try:
            ok = run(job) and ok
        except Exception:
            traceback.print_exc(); ok = False
    sys.exit(0 if ok else 1)
