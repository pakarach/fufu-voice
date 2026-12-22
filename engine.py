"""Fufu Voice Studio engine: Chatterbox TTS + voice shaping (Praat) + batch export."""
import copy
import csv
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from script_parser import ScriptParser

BASE = Path(__file__).resolve().parent
CONFIG = BASE / "config"
OUTPUT = BASE / "output"
VOICES = BASE / "voices"

BUILTIN_PASSAGE = (
    "Hello friends! Today we are going to play in the garden. "
    "Look at the flowers, they are red, yellow and blue. "
    "Can you count them with me? One, two, three! Hooray, great job!"
)
MODEL_LABELS = {
    "fish": "Fish Audio (API, ไม่ต้องใช้ GPU)",
    "original": "Chatterbox Original",
    "turbo": "Chatterbox Turbo",
}
FISH_URL = "https://api.fish.audio/v1/tts"
FISH_KEY_FILE = CONFIG / "fish_api_key.txt"
FISH_MODEL_FILE = CONFIG / "fish_model.txt"
FISH_MODELS = ["s3-pro", "drama-3", "s2.1-pro"]  # s3-pro = รุ่นใหม่ล่าสุด (แนะนำ)


def fish_model():
    try:
        m = FISH_MODEL_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        m = ""
    return m or "s3-pro"


def fish_key():
    k = os.environ.get("FISH_API_KEY", "").strip()
    if not k and FISH_KEY_FILE.exists():
        k = FISH_KEY_FILE.read_text(encoding="utf-8").strip()
    return k


def fish_tts(text, reference_id=None, retries=3, model=None):
    """Call Fish Audio TTS, return (sr, float32 mono)."""
    import io
    import requests

    key = fish_key()
    if not key:
        raise ValueError("ยังไม่ได้ใส่ Fish API key (แท็บ 'ตั้งค่า Fish')")
    body = {"text": text, "format": "wav", "latency": "normal", "normalize": True}
    if reference_id:
        body["reference_id"] = reference_id
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "model": model or fish_model()}
    for attempt in range(retries):
        r = requests.post(FISH_URL, json=body, headers=headers, timeout=180)
        if r.status_code == 429 and attempt < retries - 1:
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code != 200:
            raise ValueError(f"Fish API error {r.status_code}: {r.text[:300]}")
        wav, sr = sf.read(io.BytesIO(r.content), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return sr, wav
    raise ValueError("Fish API ไม่ตอบ (429 rate limit)")


# ---------------------------------------------------------------- audio helpers
def change_voice(wav, sr, pitch_hz=0.0, formant=1.0, pitch_range=1.0, speed=1.0, pitch_semitones=0.0):
    """Pitch / formant / speed change with Praat 'Change gender' (PSOLA). Returns float32 array."""
    if not pitch_hz and not pitch_semitones and formant == 1.0 and pitch_range == 1.0 and speed == 1.0:
        return wav.astype(np.float32)
    import parselmouth
    from parselmouth.praat import call

    snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
    target = float(pitch_hz or 0)
    if not target and pitch_semitones:
        pitch = snd.to_pitch(pitch_floor=75, pitch_ceiling=600)
        med = call(pitch, "Get quantile", 0, 0, 0.5, "Hertz")
        if med == med and med > 0:  # not NaN
            target = med * 2 ** (pitch_semitones / 12.0)
    out = call(snd, "Change gender", 75, 600, float(formant), target, float(pitch_range), 1.0 / float(speed))
    return out.values[0].astype(np.float32)


def tidy(wav, sr, pad=0.06, peak_db=-1.0):
    """Trim silence at both ends, add a short pad, normalise peak."""
    import librosa

    if len(wav) > sr // 10:
        trimmed, _ = librosa.effects.trim(wav, top_db=40)
        if len(trimmed) > sr // 20:
            wav = trimmed
    p = np.zeros(int(sr * pad), dtype=np.float32)
    wav = np.concatenate([p, wav.astype(np.float32), p])
    peak = float(np.max(np.abs(wav))) or 1.0
    return wav * (10 ** (peak_db / 20) / peak)


def split_sentences(text, limit=250):
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", text):
        if cur and len(cur) + len(s) + 1 > limit:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        parts.append(cur)
    return parts


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9ก-๙_-]+", "", s.replace(" ", "")) or "line"


# ---------------------------------------------------------------- engine
class Engine:
    def __init__(self):
        self.models, self.builtin, self.cond_key = {}, {}, {}
        self.vc = None
        self.reload()

    # ---------- config
    def reload(self):
        self.char_cfg = json.loads((CONFIG / "characters.json").read_text(encoding="utf-8"))
        self.emo_cfg = json.loads((CONFIG / "emotions.json").read_text(encoding="utf-8"))
        _p = json.loads((CONFIG / "pronounce.json").read_text(encoding="utf-8"))
        self.pron = _p.get("replace", {})
        self.pron_rx = [(re.compile(a), b) for a, b in _p.get("regex", [])]   # Thai has no word gaps: regex rules
        self.chars = {c["id"]: c for c in self.char_cfg["characters"]}
        self.parser = ScriptParser(self.char_cfg["characters"], self.emo_cfg["emotions"])

    def save_characters(self):
        (CONFIG / "characters.json").write_text(
            json.dumps(self.char_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        self.reload()

    def char_choices(self):
        return [(f'{c["name"]}' + ("" if self.ref_path(c["id"]) else "  (ยังไม่มีเสียงต้นแบบ)"), c["id"])
                for c in self.char_cfg["characters"]]

    def emotion_choices(self):
        return ["(ไม่ระบุ)"] + list(self.emo_cfg["emotions"].keys())

    def ref_path(self, cid):
        c = self.chars.get(cid)
        if not c or not c.get("ref"):
            return None
        p = BASE / c["ref"]
        return p if p.exists() else None

    def apply_pronounce(self, text):
        for k, v in sorted(self.pron.items(), key=lambda kv: -len(kv[0])):
            text = re.sub(rf"(?<![\w-]){re.escape(k)}(?![\w-])", v, text, flags=re.IGNORECASE)
        for rx, v in getattr(self, "pron_rx", []):
            text = rx.sub(v, text)
        return text

    # ---------- models
    @staticmethod
    def device():
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"  # Mac Apple Silicon
        print("[warn] ไม่เจอ GPU — จะรันบน CPU (ช้ามาก)")
        return "cpu"

    def model(self, kind):
        if kind not in self.models:
            print(f"[load] Chatterbox {kind} … (ครั้งแรกจะดาวน์โหลดโมเดลจาก Hugging Face)")
            dev = self.device()
            if kind == "turbo":
                from chatterbox.tts_turbo import ChatterboxTurboTTS
                m = ChatterboxTurboTTS.from_pretrained(device=dev)
            else:
                from chatterbox.tts import ChatterboxTTS
                m = ChatterboxTTS.from_pretrained(device=dev)
            self.models[kind] = m
            self.builtin[kind] = copy.deepcopy(m.conds)
            self.cond_key[kind] = "builtin"
        return self.models[kind]

    def vc_model(self):
        if self.vc is None:
            from chatterbox.vc import ChatterboxVC
            self.vc = ChatterboxVC.from_pretrained(device=self.device())
        return self.vc

    def _use_voice(self, kind, ref, exaggeration):
        m = self.model(kind)
        if ref is None:
            if self.cond_key[kind] != "builtin":
                m.conds = copy.deepcopy(self.builtin[kind])
                self.cond_key[kind] = "builtin"
            return m
        key = f"{ref}|{os.path.getmtime(ref)}"
        if self.cond_key[kind] != key:
            if kind == "turbo":
                m.prepare_conditionals(str(ref))
            else:
                m.prepare_conditionals(str(ref), exaggeration=exaggeration)
            self.cond_key[kind] = key
        return m

    # ---------- synthesis
    def params(self, cid, emotion):
        e = dict(self.emo_cfg["default"])
        if emotion and emotion in self.emo_cfg["emotions"]:
            e.update({k: v for k, v in self.emo_cfg["emotions"][emotion].items() if k != "aliases"})
        c = self.chars.get(cid, {})
        e["exaggeration"] = float(np.clip(e["exaggeration"] + c.get("exaggeration_bias", 0.0), 0.25, 1.5))
        return e

    def synth(self, text, cid, emotion="", kind="original", seed=0, cues=(), post=True):
        if kind == "fish":
            return self.synth_fish(text, cid, emotion, cues, post)
        import torch

        p = self.params(cid, emotion)
        ref = self.ref_path(cid)
        m = self._use_voice(kind, ref, p["exaggeration"])
        spoken = self.apply_pronounce(text)
        if kind == "turbo":
            tags = [p["turbo_tag"]] if p.get("turbo_tag") else []
            tags += [f"[{c}]" for c in cues if c in ("laugh", "chuckle", "cough", "sigh", "gasp")]
            if tags:
                spoken = " ".join(dict.fromkeys(tags)) + " " + spoken
        chunks = []
        for i, part in enumerate(split_sentences(spoken)):
            torch.manual_seed(int(seed) + i)
            if kind == "turbo":
                w = m.generate(part, temperature=p["temperature"])
            else:
                w = m.generate(part, exaggeration=p["exaggeration"], cfg_weight=p["cfg"],
                               temperature=p["temperature"])
            chunks.append(w.squeeze(0).cpu().numpy())
            if i:
                chunks.insert(-1, np.zeros(int(m.sr * 0.15), dtype=np.float32))
        wav, sr = np.concatenate(chunks), m.sr
        if post:
            wav = self.post_process(wav, sr, cid)
        return sr, tidy(wav, sr)

    def fish_tag(self, emotion, raw="", cues=()):
        tags = []
        e = self.emo_cfg["emotions"].get(emotion)
        if e is not None:
            if e.get("fish_tag"):
                tags.append(e["fish_tag"])
        elif raw and re.fullmatch(r"[A-Za-z][A-Za-z \-]*", raw):
            tags.append(f"[{raw.strip()}]")  # free-form English cue, e.g. <very sleepy>
        for c in cues:
            key = self.parser.match_emotion(c)
            ce = self.emo_cfg["emotions"].get(key)
            if ce and ce.get("fish_tag") and ce["fish_tag"] not in tags:
                tags.append(ce["fish_tag"])
        return " ".join(tags)

    def synth_fish(self, text, cid, emotion="", cues=(), post=True, raw=""):
        c = self.chars.get(cid, {})
        tag = self.fish_tag(emotion, raw, cues)
        spoken = self.apply_pronounce(text)
        sr, wav = fish_tts(f"{tag} {spoken}".strip(), c.get("fish_id") or None, model=c.get("fish_model"))   # fish_model ในตัวละคร = ใช้รุ่นนั้นแทนค่ารวม
        if post:
            wav = self.post_process(wav, sr, cid)
        return sr, tidy(wav, sr)

    def post_process(self, wav, sr, cid, override=None):
        c = self.chars.get(cid, {})
        po = dict({"pitch_semitones": 0, "formant": 1.0, "speed": 1.0}, **c.get("post", {}))
        if override:
            po.update(override)
        return change_voice(wav, sr, formant=po["formant"], speed=po["speed"],
                            pitch_semitones=po["pitch_semitones"])

    # ---------- reference voices
    def make_reference(self, cid, source, src_audio=None, pitch_hz=None, formant=None,
                       pitch_range=None, save=True):
        """source: 'upload' (src_audio path) or 'builtin-original' / 'builtin-turbo'."""
        import librosa

        c = self.chars[cid]
        mr = dict(c.get("make_ref", {}))
        pitch_hz = mr.get("pitch_hz", 0) if pitch_hz is None else pitch_hz
        formant = mr.get("formant", 1.0) if formant is None else formant
        pitch_range = mr.get("pitch_range", 1.0) if pitch_range is None else pitch_range
        if source.startswith("builtin"):
            kind = source.split("-", 1)[1]
            m = self._use_voice(kind, None, 0.5)
            import torch
            torch.manual_seed(1234)
            w = m.generate(BUILTIN_PASSAGE) if kind == "turbo" else m.generate(BUILTIN_PASSAGE, exaggeration=0.55)
            wav, sr = w.squeeze(0).cpu().numpy(), m.sr
        else:
            if not src_audio:
                raise ValueError("อัปโหลดหรืออัดเสียงต้นทางก่อน")
            wav, sr = librosa.load(src_audio, sr=24000, mono=True)
        wav = tidy(change_voice(wav, sr, pitch_hz=pitch_hz, formant=formant, pitch_range=pitch_range), sr, pad=0.1)
        secs = len(wav) / sr
        if secs < 6:
            raise ValueError(f"เสียงต้นแบบยาวแค่ {secs:.1f} วินาที — ต้องยาวอย่างน้อย 6 วินาที (แนะนำ 10–15)")
        if save:
            VOICES.mkdir(exist_ok=True)
            dest = BASE / (c.get("ref") or f"voices/{cid}.wav")
            sf.write(dest, wav[: int(sr * 20)], sr)
            c["ref"] = str(dest.relative_to(BASE)).replace("\\", "/")
            c["make_ref"] = {"pitch_hz": pitch_hz, "formant": formant, "pitch_range": pitch_range}
            self.save_characters()
        return sr, wav

    # ---------- voice conversion ("act it yourself")
    def convert(self, audio_path, cid):
        ref = self.ref_path(cid)
        vc = self.vc_model()
        if not hasattr(self, "_vc_builtin"):
            self._vc_builtin = copy.deepcopy(getattr(vc, "ref_dict", None))
        if ref is None:
            vc.ref_dict = copy.deepcopy(self._vc_builtin)
        w = vc.generate(audio_path, target_voice_path=str(ref) if ref else None)
        wav, sr = w.squeeze(0).cpu().numpy(), vc.sr
        return sr, tidy(self.post_process(wav, sr, cid), sr)

    # ---------- batch
    def run_script(self, script, kind="original", takes=1, project="", seed=0, gap=0.35, progress=None):
        lines, warnings = self.parser.parse(script)
        if not lines:
            raise ValueError("ไม่เจอบรรทัดบทพูดในสคริปต์")
        project = safe_name(project) or time.strftime("script_%Y%m%d_%H%M%S")
        out = OUTPUT / project
        if out.exists():
            shutil.rmtree(out)
        (out / "lines").mkdir(parents=True)
        (out / "script.txt").write_text(script, encoding="utf-8")
        rows, scene, sr = [], [], 24000
        total = len(lines) * takes
        done = 0
        for ln in lines:
            if not ln.known:
                warnings.append(f"#{ln.index} {ln.name}: ไม่รู้จักตัวละคร — ใช้เสียง built-in")
            elif kind == "fish":
                if not self.chars[ln.character].get("fish_id"):
                    warnings.append(f"#{ln.index} {ln.name}: ยังไม่มี Fish Voice ID — ใช้เสียง default ของ Fish")
            elif not self.ref_path(ln.character):
                warnings.append(f"#{ln.index} {ln.name}: ยังไม่มีเสียงต้นแบบ — ใช้เสียง built-in")
            for t in range(takes):
                if progress:
                    progress(done / total, desc=f"#{ln.index} {ln.name} take {t + 1}/{takes}")
                if kind == "fish":
                    sr, wav = self.synth_fish(ln.text, ln.character, ln.emotion, ln.cues, raw=ln.raw_emotion)
                else:
                    sr, wav = self.synth(ln.text, ln.character, ln.emotion, kind, seed + ln.index * 100 + t, ln.cues)
                suffix = f"_t{t + 1}" if takes > 1 else ""
                fname = f"{ln.index:03d}_{safe_name(ln.name)}_{ln.emotion or 'none'}{suffix}.wav"
                sf.write(out / "lines" / fname, wav, sr)
                if t == 0:
                    scene += [wav, np.zeros(int(sr * gap), dtype=np.float32)]
                rows.append([ln.index, ln.name, ln.raw_emotion or "-", ln.text, fname, round(len(wav) / sr, 2)])
                done += 1
        scene_path = out / f"{project}_all_lines.wav"
        sf.write(scene_path, np.concatenate(scene), sr)
        with open(out / "index.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["no", "character", "emotion", "text", "file", "seconds"])
            w.writerows(rows)
        zip_path = shutil.make_archive(str(OUTPUT / project), "zip", out)
        return {"rows": rows, "warnings": warnings, "scene": str(scene_path), "zip": zip_path, "folder": str(out)}
