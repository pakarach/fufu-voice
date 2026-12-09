"""Parse Fufu Kindy scripts into (character, emotion, text) lines.

Accepted formats (can be mixed):

  Kiki                     <- header line = a character name (with or without ':', '##', '**', [ ])
  <surprised> Oh no!       <- expression in <> before the line (optional)
  <happy> Yay!

  Toby: <excited> Let's go!   <- inline "Name: line"

Ignored: empty lines, lines starting with '//' or '#!'.
Stage directions in (round brackets) or *asterisks* are removed from the spoken text.
"""
import re
from dataclasses import dataclass, field

TAG_RE = re.compile(r"<\s*([^<>]+?)\s*>")
BULLET_RE = re.compile(r"^\s*(?:[-•*]|\d+[.)])\s+")
DIRECTION_RE = re.compile(r"\([^)]*\)|\*[^*]+\*")


@dataclass
class Line:
    index: int
    character: str          # character id, or the raw name if unknown
    name: str               # display name
    emotion: str            # canonical emotion key ("" if none)
    raw_emotion: str
    text: str
    cues: list = field(default_factory=list)
    known: bool = True


def _norm(s):
    return re.sub(r"[\s_.\-]+", " ", s.strip().lower()).strip()


class ScriptParser:
    def __init__(self, characters, emotions):
        self.alias = {}
        for c in characters:
            for a in [c["id"], c["name"], *c.get("aliases", [])]:
                self.alias[_norm(a)] = c
        self.emo_alias = {}
        for key, e in emotions.items():
            self.emo_alias[_norm(key)] = key
            for a in e.get("aliases", []):
                self.emo_alias[_norm(a)] = key

    def match_character(self, name):
        return self.alias.get(_norm(name))

    def match_emotion(self, word):
        return self.emo_alias.get(_norm(word), "")

    def _header(self, line):
        """Return character name if the line is just a header, else None."""
        s = line.strip()
        if "<" in s:
            return None
        s2 = re.sub(r"^[#\s]+", "", s)
        s2 = s2.strip("*[] ").rstrip(":：").strip("*[] ")
        if not s2:
            return None
        if self.match_character(s2):
            return s2
        # unknown header: short, ends with ':' and no sentence punctuation
        if s.rstrip("*] ").endswith((":", "：")) and len(s2) <= 30 and not re.search(r"[.!?,]", s2):
            return s2
        return None

    def parse(self, script):
        lines, warnings = [], []
        current = None
        for ln_no, raw in enumerate(script.splitlines(), 1):
            if not raw.strip() or raw.strip().startswith(("//", "#!")):
                continue
            head = self._header(raw)
            if head is not None:
                current = head
                if not self.match_character(head):
                    warnings.append(f"บรรทัด {ln_no}: ไม่รู้จักตัวละคร '{head}' (จะใช้เสียง built-in)")
                continue
            body = BULLET_RE.sub("", raw).strip()
            speaker = current
            m = re.match(r"^([^<>:：]{1,30})[:：]\s*(.+)$", body)
            if m and self.match_character(m.group(1)):
                speaker, body = m.group(1), m.group(2)
            if speaker is None:
                warnings.append(f"บรรทัด {ln_no}: ไม่มีชื่อตัวละครก่อนบรรทัดนี้ — ข้าม")
                continue
            tags = TAG_RE.findall(body)
            text = TAG_RE.sub(" ", body)
            directions = DIRECTION_RE.findall(text)
            text = DIRECTION_RE.sub(" ", text)
            text = re.sub(r"\s+", " ", text).strip().strip('"“”')
            if not text:
                continue
            emotion, raw_emo, cues = "", "", []
            for t in tags:
                key = self.match_emotion(t)
                if key and not emotion:
                    emotion, raw_emo = key, t
                else:
                    cues.append(t)
                    if key == "laugh":
                        cues[-1] = "laugh"
            if tags and not emotion:
                raw_emo = tags[0]
                warnings.append(f"บรรทัด {ln_no}: ไม่รู้จักอารมณ์ <{tags[0]}> — ใช้ค่ากลาง (เพิ่มได้ใน config/emotions.json)")
            cues += [d.strip("()* ") for d in directions]
            c = self.match_character(speaker)
            lines.append(Line(
                index=len(lines) + 1,
                character=c["id"] if c else _norm(speaker).replace(" ", "_"),
                name=c["name"] if c else speaker,
                emotion=emotion, raw_emotion=raw_emo, text=text, cues=cues, known=bool(c),
            ))
        return lines, warnings
