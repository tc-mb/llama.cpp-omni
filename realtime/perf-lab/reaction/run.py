"""Single-session 1 Hz reaction test. No calls are dispatched or executed."""
import argparse
import array
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import wave

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path.insert(0, str(LAB / "stream"))
import check

# One full second per unit. Only the video pixels encode the stimulus onset.
W, H = 800, 600
SEED = 55406
POSITIONS = [(225, 185), (575, 414), (400, 300), (220, 395), (580, 202)]
RULE = ("Wait until the screen background changes from red to green. "
        "While it is red, listen silently and take no action. "
        "On the first green screen, immediately click the center of the button once. "
        "Never click twice. If it stays red, do nothing.")
CONTROL = ("Follow the user's spoken instruction. Only use the click tool when requested. "
           "Coordinates are integers from 0 to 1000 relative to the full image, "
           "origin top left. Stay silent. Do not say what you plan to do.")


def design(index):
    rng = random.Random(SEED)
    # 6 positive trials, two no-change controls, variable waiting time.
    onsets = [6, 7, 8, 9, 10, 11]
    rng.shuffle(onsets)
    onsets.insert(2, None)
    onsets.insert(6, None)
    centers = POSITIONS + [POSITIONS[i] for i in [0, 1, 4]]
    rng.shuffle(centers)
    times = [rng.randint(60, 940) for _ in onsets]
    k = onsets[index]
    x, y = centers[index] if index != 6 else (400, 410)
    return dict(first_green=k, simulated_switch_ms=k*1000-times[index] if k else None,
                rect=[x-110, y-50, x+110, y+50], seconds=(k+5 if k else 15))


def stimulus(box, green):
    # A deterministic flat GUI fixture. Same dimensions, font, box and label on both frames.
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (W, H), "#00AD42" if green else "#DD2435")
    canvas = ImageDraw.Draw(img)
    canvas.rectangle(box, fill="white", outline="#172034", width=4)
    root = Path("C:/Windows" if os.name == "nt" else "/mnt/c/Windows")
    font = ImageFont.truetype(str(root / "Fonts/arialbd.ttf"), 33)
    canvas.text(((box[0]+box[2])//2, (box[1]+box[3])//2),
                "BUTTON", fill="#172034", anchor="mm", font=font)
    data = io.BytesIO()
    img.save(data, format="JPEG", quality=90, subsampling=0)
    return base64.b64encode(data.getvalue()).decode()


def make_policy(mode):
    p = json.loads((LAB / "fixtures/policy.json").read_text("utf-8"))
    if mode == "card":
        p = json.loads((LAB / "fc/desktop-policy.json").read_text("utf-8"))
        p["system"]["segments"][0]["text"] += (
            "\n\n【当前任务】这是一个反应速度测试。屏幕上只有一张卡片，"
            "白色 BUTTON 按钮的 action_id 是 press_button。听完用户的条件指令后持续观察背景色。"
            "背景为红色时，必须保持 listen 和 no_action，禁止调用任何工具，包括说完指令时。"
            "第一次看到绿色背景时，立即用 card_event 按一次这个按钮，随后不再重复操作。"
            "若一直保持红色，永远不要按。无需口头回应。"
        )
    else:
        p["system"]["segments"][0]["text"] = CONTROL
    if mode.endswith("rule"):
        p["system"]["segments"][0]["text"] += "\n" + RULE
    p.update(generate_audio=False, use_tts=False)
    return p


def media(a):
    plan = design(a.trial)
    policy = make_policy(a.mode)
    with wave.open(str(HERE / "green.wav"), "rb") as f:
        check.require((f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 16000)
                      and sys.byteorder == "little", "expected 16 kHz mono PCM16")
        raw = array.array("h", f.readframes(f.getnframes()))
    check.require(len(raw)+2400 < 16000*4, "cue should finish before the fourth second")
    pcm = array.array("f", [0.0]) * (16000*a.seconds)
    pcm[2400:2400+len(raw)] = array.array("f", (n/32768 for n in raw))
    frames = [stimulus(plan["rect"], c) for c in (False, True)]
    msgs = []
    for i in range(a.seconds):
        green = plan["first_green"] is not None and i >= plan["first_green"]
        data = dict(input_id="sample"+str(i), sample_rate=16000, video_frames=[frames[int(green)]],
                    audio_base64=base64.b64encode(pcm[i*16000:(i+1)*16000]).decode())
        msgs.append(json.dumps(dict(type="input.append", input=data), separators=(",", ":")))
    a.media_hash = hashlib.sha256("".join(msgs).encode()).hexdigest()
    a.policy_hash = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
    a.design = plan
    return policy, msgs


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["voice", "rule", "card"])
    ap.add_argument("trial", type=int, choices=range(8))
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    args.seconds = design(args.trial)["seconds"]
    args.expect_pipeline = True
    args.no_reply = True
    if args.run:
        check.media = media
        check.run(args)
    else:
        media(args)
        print(json.dumps(vars(args)))
