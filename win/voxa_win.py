#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Voxa для Windows — голосовая диктовка.
Зажми горячую клавишу → говори → отпусти → текст вставится в активное поле.
Иконка живёт в системном трее.
"""

import os
import io
import re
import sys
import json
import time
import threading
import winsound

try:
    import numpy as np
    import sounddevice as sd
    import pyperclip
    from pynput import keyboard
    import pystray
    from PIL import Image, ImageDraw
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)

# ─────────── данные/настройки ───────────
DATA_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "Voxa")
os.makedirs(DATA_DIR, exist_ok=True)
CFG = os.path.join(DATA_DIR, "voxa.json")
LOG = os.path.join(DATA_DIR, "voxa.log")

SETTINGS = {
    "trigger":  "ctrl_r",   # правый Ctrl (hold-to-talk)
    "language": "ru",       # auto | ru | en
    "style":    "raw",      # raw | short | business | list
    "sounds":   True,
}


def rlog(m):
    try:
        open(LOG, "a", encoding="utf-8").write(time.strftime("%H:%M:%S ") + str(m) + "\n")
    except Exception:
        pass


def load_cfg():
    try:
        SETTINGS.update(json.load(open(CFG, encoding="utf-8")))
    except Exception:
        pass


def save_cfg():
    try:
        json.dump(SETTINGS, open(CFG, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    except Exception as e:
        rlog("save fail %r" % e)


SR = 16000
BLOCK = 800
VOICE_ABS = 55
_whisper = {"model": None}
kb = keyboard.Controller()

recording = False
frames = []
stream = None
had_voice = False
lock = threading.Lock()


def load_whisper_bg():
    def _l():
        try:
            from faster_whisper import WhisperModel
            _whisper["model"] = WhisperModel("small", device="cpu", compute_type="int8")
            rlog("whisper ready")
        except Exception as e:
            rlog("whisper fail %r" % e)
    threading.Thread(target=_l, daemon=True).start()


def beep(kind):
    if not SETTINGS.get("sounds", True):
        return
    freq = {"start": 880, "stop": 660, "ok": 990, "err": 300}.get(kind, 700)
    threading.Thread(target=lambda: winsound.Beep(freq, 90), daemon=True).start()


def audio_cb(indata, n, t, status):
    global had_voice
    b = indata[:, 0].copy()
    frames.append(b)
    if float(np.sqrt(np.mean(b.astype(np.float32) ** 2)) + 1e-6) > VOICE_ABS:
        had_voice = True


def start_rec():
    global recording, frames, stream, had_voice
    with lock:
        if recording:
            return
        recording = True
        frames = []
        had_voice = False
    try:
        stream = sd.InputStream(samplerate=SR, channels=1, dtype="int16",
                                blocksize=BLOCK, callback=audio_cb)
        stream.start()
        rlog("REC start")
        beep("start")
    except Exception as e:
        with lock:
            recording = False
        rlog("mic fail %r" % e)
        beep("err")


def stop_rec():
    global recording, stream
    with lock:
        if not recording:
            return
        recording = False
    try:
        if stream:
            stream.stop(); stream.close()
    except Exception:
        pass
    stream = None
    if not had_voice or not frames:
        rlog("silence")
        beep("err")
        return
    audio = np.concatenate(frames).tobytes()
    threading.Thread(target=recognize_and_paste, args=(audio,), daemon=True).start()


def recognize_and_paste(raw):
    text = None
    m = _whisper["model"]
    if m is not None:
        try:
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            lang = SETTINGS.get("language", "ru")
            kw = dict(beam_size=5, vad_filter=True)
            if lang != "auto":
                kw["language"] = lang
            segs, _ = m.transcribe(x, **kw)
            text = " ".join(s.text.strip() for s in segs).strip()
        except Exception as e:
            rlog("recog fail %r" % e)
    if not text:
        beep("err")
        return
    style = SETTINGS.get("style", "raw")
    if style != "raw":
        text = local_style(text, style)
    rlog("OUT: %s" % text)
    paste(text)
    beep("ok")


def paste(text):
    try:
        pyperclip.copy(text)
        time.sleep(0.12)
        kb.press(keyboard.Key.ctrl)
        kb.press("v"); kb.release("v")
        kb.release(keyboard.Key.ctrl)
    except Exception as e:
        rlog("paste fail %r" % e)


# ─────────── локальные стили (без ключа) ───────────
_FILLERS = ["короче", "типа", "как бы", "ну вот", "вот", "значит", "в общем",
            "это самое", "собственно", "в принципе", "походу", "то есть", "ээ", "эээ", "ммм"]
_LEAD = ["ну", "слушай", "смотри", "блин"]
_PROF = {r"\bхуй\w*": "фиг", r"\bхер\w*": "фиг", r"\bбл\w*дь\b": "блин",
         r"\bбля\b": "блин", r"\bпизд\w*": "капец", r"\bсук[аи]\b": "блин",
         r"\bёб\w*": "чёрт", r"\bеб\w*": "чёрт", r"\bнахуй\b": "нафиг"}


def _tidy(s):
    s = re.sub(r"\s+([,.!?…])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,")
    s = re.sub(r"([.!?]\s+|^)([а-яёa-z])", lambda m: m.group(1) + m.group(2).upper(), s)
    if s and s[-1] not in ".!?…":
        s += "."
    return s


def _strip(t):
    t = " " + t + " "
    for f in _FILLERS:
        t = re.sub(r"(?i)[,\s]*\b" + re.escape(f) + r"\b[,\s]*", " ", t)
    for _ in range(2):
        for f in _LEAD:
            t = re.sub(r"(?i)(^\s*|[.!?]\s+)" + re.escape(f) + r"[,\s]+",
                       lambda m: m.group(1), t)
    t = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", t, flags=re.I)
    return _tidy(t)


def local_style(text, style):
    if style == "list":
        parts = re.split(r"(?<=[.!?…])\s+", text.strip())
        parts = [p.strip(" .!?…,") for p in parts if p.strip(" .!?…,")]
        if len(parts) <= 1:
            parts = re.split(r"\s*,\s*|\s+и\s+", text.strip(" .!?…,"))
            parts = [p.strip() for p in parts if len(p.strip()) > 2]
        return "\n".join("— " + (p[0].upper() + p[1:] if p else p) for p in parts) or _tidy(text)
    if style == "short":
        return _strip(text)
    if style == "business":
        t = _strip(text)
        for pat, rep in _PROF.items():
            t = re.sub(pat, rep, t, flags=re.I)
        return _tidy(t)
    return text


# ─────────── трей + горячая клавиша ───────────
def make_icon(active=False):
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    col = (255, 77, 109) if active else (109, 94, 252)
    d.rounded_rectangle([6, 6, 58, 58], radius=16, fill=col)
    for i, h in enumerate([16, 30, 40, 26]):
        x = 21 + i * 7
        d.rounded_rectangle([x, 32 - h // 2, x + 4, 32 + h // 2], radius=2, fill="white")
    return img


def key_id(key):
    if isinstance(key, keyboard.Key):
        return "key:" + key.name
    if isinstance(key, keyboard.KeyCode) and key.vk is not None:
        return "vk:%d" % key.vk
    return None


def main():
    load_cfg()
    open(LOG, "w").close()
    rlog("=== VOXA WIN старт === trigger=%s" % SETTINGS["trigger"])
    load_whisper_bg()

    trig = "key:" + SETTINGS.get("trigger", "ctrl_r")

    def on_press(k):
        if key_id(k) == trig:
            start_rec()

    def on_release(k):
        if key_id(k) == trig:
            stop_rec()

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()

    # трей-меню
    def set_lang(l):
        def f(icon, item):
            SETTINGS["language"] = l; save_cfg()
        return f

    def set_style(s):
        def f(icon, item):
            SETTINGS["style"] = s; save_cfg()
        return f

    def toggle_sounds(icon, item):
        SETTINGS["sounds"] = not SETTINGS.get("sounds", True); save_cfg()

    def quit_app(icon, item):
        listener.stop(); icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("Voxa — зажми правый Ctrl и говори", None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Язык", pystray.Menu(
            pystray.MenuItem("Авто", set_lang("auto"),
                             checked=lambda i: SETTINGS.get("language") == "auto", radio=True),
            pystray.MenuItem("Русский", set_lang("ru"),
                             checked=lambda i: SETTINGS.get("language") == "ru", radio=True),
            pystray.MenuItem("English", set_lang("en"),
                             checked=lambda i: SETTINGS.get("language") == "en", radio=True),
        )),
        pystray.MenuItem("Стиль текста", pystray.Menu(
            pystray.MenuItem("Как сказал", set_style("raw"),
                             checked=lambda i: SETTINGS.get("style") == "raw", radio=True),
            pystray.MenuItem("Короче", set_style("short"),
                             checked=lambda i: SETTINGS.get("style") == "short", radio=True),
            pystray.MenuItem("Деловой", set_style("business"),
                             checked=lambda i: SETTINGS.get("style") == "business", radio=True),
            pystray.MenuItem("Список", set_style("list"),
                             checked=lambda i: SETTINGS.get("style") == "list", radio=True),
        )),
        pystray.MenuItem("Звуки", toggle_sounds,
                         checked=lambda i: SETTINGS.get("sounds", True)),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Выход", quit_app),
    )

    icon = pystray.Icon("Voxa", make_icon(False), "Voxa — голос в текст", menu)
    rlog("tray run")
    icon.run()


if __name__ == "__main__":
    main()
