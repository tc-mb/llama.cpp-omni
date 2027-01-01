"""Render a local report from the immutable event traces without contacting the gateway."""
from html import escape
from score import evaluate, read, summary, HERE, design, click

HEAD = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MiniCPM-o · 绿屏反应测试</title>
<style>
*{box-sizing:border-box} body{background:#f3f5f8;color:#172536;margin:auto;max-width:1120px;padding:32px 4vw 72px;font:15px/1.65 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:32px;line-height:1.3;margin:8px 0 20px} h2{font-size:20px;margin:26px 0 6px}
p{margin:5px 0 13px} small,.muted{color:#536375;font-size:13px}
section{background:white;border-radius:17px;margin:22px 0;padding:1px 24px 22px;box-shadow:0 2px 6px #29364f0c}
.top{letter-spacing:1px;font-size:12px;font-weight:700;color:#336281} a{color:#215988;text-underline-offset:4px}
details{border-top:1px solid #e2e8ec}
summary,.axis{display:grid;align-items:center;grid-template-columns:110px 1fr 164px;gap:12px;list-style:none;padding:12px 0;cursor:pointer}
summary::-webkit-details-marker{display:none} summary:hover{background:#f6fafd}
summary:focus-visible{outline:2px solid #276eaf} summary b:before{content:'＋ ';color:#8492a4}details[open] summary b:before{content:'− '}
.axis{font-size:12px;color:#526072;cursor:default}.axis>span:last-child{text-align:right}.tick{position:relative;height:18px;margin:0}
.tick span{position:absolute;transform:translateX(-50%)}
.rail{position:relative;background:#f2f4f8;height:24px;border-radius:5px;overflow:hidden}
.rail:after{content:"";position:absolute;inset:0;background:repeating-linear-gradient(to right,#26495d20 0px,#26495d20 1px,transparent 1px,transparent 6.25%);pointer-events:none}
.strip,.bar{position:absolute;top:0;bottom:0}.strip{background:#fad8d3}.go{background:#b4ebd6}.wait{background:repeating-linear-gradient(125deg,#f3e3ac 0 4px,#fff5cf 4px 8px)}
.bar{background:#283e66;z-index:1;top:6px;bottom:6px;border-radius:3px;min-width:2px}
.good{color:#09654f}.bad{color:#a73025}.result{font-weight:650;text-align:right;font-size:14px}
.tag{display:inline-block;width:18px;height:10px;border-radius:2px;margin:0 5px 0 12px}
.detail{padding:5px 10px 15px 25px;overflow-wrap:anywhere}
@media(max-width:680px){body{padding:16px 10px}h1{font-size:26px}section{padding:1px 12px 12px}summary,.axis{grid-template-columns:1fr 1fr;gap:4px}
.rail,.tick{grid-row:2;grid-column:1/-1}.axis>span:last-child{text-align:right}.detail{padding:4px 0 12px}}
</style></head><body>
<div class="top">MINICPM-O 5.5　/　V4　/　1 FPS</div>
<h1>从看见绿屏到发出点击</h1>
<p>每轮先播放同一条英文指令，要求等到屏幕变绿再点击一次。试次 2 和 6 全程保持红色。
以下只显示网关收到的模型调用，未执行桌面操作。展开一行可查看坐标、调用时间和目标。</p>
<p class="muted"><i class="tag" style="background:#fad8d3"></i>红屏
<i class="tag wait"></i>模拟变色后等待下一帧
<i class="tag" style="background:#b4ebd6"></i>已发绿帧
<i class="tag" style="background:#283e66"></i>调用开始至参数齐全</p>
<p class="muted">横轴以第一帧计划发送时刻为零点。合格延迟从实际发送首个绿帧开始计算，漏点、抢跑、重复和目标错误均不计入合格延迟。点击按像素范围核对，卡片按按钮 ID 核对。</p>
"""

def bar(css, start, stop):
    return f'<i class="{css}" style="left:{start/160:.4f}%;width:{(stop-start)/160:.4f}%"></i>'


def plot(d, mode):
    r = evaluate(d)
    sent = [1000*i+delay for i, delay in enumerate(d["send_late_ms"])]
    k = r["green"]
    p = design(r["trial"])
    end = p["seconds"]*1000
    label = "合格" if r["success"] else "失败"
    if k is None:
        rail = bar("strip", 0, end)
        label = "红屏未点" if r["success"] else "红屏误点"
        info = "全程红屏"
    else:
        switch = p["simulated_switch_ms"]
        rail = bar("strip", 0, switch) + bar("strip wait", switch, sent[k]) + bar("strip go", sent[k], end)
        info = f'首个绿帧 {sent[k]/1000:.3f} s，采样等待 {r["sampling_ms"]:.0f} ms，绿帧提交 {r["green_frame_ms"]:.0f} ms'
        if r["success"]:
            item = r["post"][0]
            label += f' · {item["done_ms"]:.0f} ms'
            info += f'，模拟变色至调用完成 {item["simulated_ms"]:.0f} ms'
        elif r["early"]:
            label = "抢跑" + ("且重复" if r["attempts"] > 1 else "")
        elif not r["post"]:
            label = "未调用"
        else:
            label = "重复调用" if r["attempts"] > 1 else "目标错误"
    info += "<br>" + ("目标 ID 为 press_button" if mode == "card" else f'800 × 600 像素画面，目标框 {p["rect"]}')
    begins = [(i, sent[i]+t) for ev,i,t in d["timing"] if ev == "response.tool_call.begin"]
    for (i,t), c in zip(begins, d["calls"]):
        stop = c["at_s"]*1000
        assert stop < 16000
        rail += bar("bar", t, stop)
        action = c["call"]
        args = action["arguments"]
        info += f'<br>{t/1000:.3f} 至 {stop/1000:.3f} s　' + escape(str(action["name"])+" "+str(args))
        if mode != "card":
            info += "　框内" if click(action, p["rect"]) else "　框外"
        if k is not None and i >= k:
            info += f'，首绿帧至开始 {t-sent[k]:.0f} ms，至完成 {stop-sent[k]:.0f} ms'
    css = "good" if r["success"] else "bad"
    return (f'<details><summary><b>试次 {r["trial"]}</b><div class="rail">{rail}</div>'
            f'<span class="result {css}">{label}</span></summary><div class="detail">{info}</div></details>')


def build():
    html = HEAD
    for mode, title in [("card", "Desktop 七工具 · 卡片 ID"), ("voice", "语音指令 · 坐标点击"), ("rule", "语音和文字规则 · 坐标点击")]:
        runs = [read(HERE / "results" / f"{mode}{i}.json") for i in range(8)]
        stats = summary([evaluate(d) for d in runs])
        total = stats["strict"]
        html += f'<section><h2>{title}</h2><p>变绿合格 {total} / 6　抢跑 {stats["premature"]} / 6　红屏误点 {stats["false_alarms"]} / 2'
        if total:
            html += f'　合格完成中位数 {stats["valid_median"]["done_ms"]:.0f} ms'
        html += '</p><div class="axis"><span>展开查看</span><div class="tick">'
        html += ''.join(f'<span style="left:{t*6.25}%">{t}</span>' for t in range(0,17,2))
        html += '</div><span>时间单位为秒</span></div>'
        html += ''.join(plot(d, mode) for d in runs) + '</section>'
    html += '<p>每轮独立会话，共 24 轮。三组使用相同音视频，工具和提示不同。卡片成功不代表能准确定位像素。</p></body></html>'
    (HERE / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    build()
