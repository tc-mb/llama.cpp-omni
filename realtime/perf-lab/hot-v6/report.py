"""Render the local experiment table from observed values only."""
from pathlib import Path
import csv
base=Path(__file__).resolve().parent
def load(name):return list(csv.DictReader((base/'results'/name).open()))
s=load('compare.csv')
v=load('validation.csv')
rows=[]
for x in v:
    tag=x['name']
    name={'base1':'v5','static1':'v6 固定热集','mix1':'v6 动态，包含单步','mix2':'v6 动态，跳过单步','disk1':'v6 动态，跳过单步，D 盘'}[tag]
    a=next(r for r in s if r['case']=='Desktop' and r['name']==tag)
    all_av=next(r for r in s if r['case']=='All' and r['name']==tag)
    assert all(x[k]=='True' for k in ('order','config','kv','output_digest','output','tool_args'))
    assert a['n']=='46' and all_av['n']=='70'
    rows.append(f"| {name} ({tag}) | {a['p50']} | {a['p95']} | {a['max']} | {a['prefill']} | {a['tool_med']} | {x['green_ms']} | {x['text_45_step_ms']} | {all_av['over']} |")
intro="""
## 2027-01-01 流式测试

单位为 ms。前五列指标来自 16 + 30 帧 Desktop，提交从实际发送该帧起计，预填充为后端单帧日志中位，工具为 6 次回调中位。变绿一列来自每组一次绿屏触发，翻译取首帧后端非语音解码 45 步的总耗时。最后一列计入所有 5 场共 70 帧。除 disk1 外都从同一份已核验内存副本加载。

| 方案 | 提交中位 | 提交 P95 | 最慢 | 预填中位 | 工具中位 | 变绿至调用 | 翻译 45 步 | 超过 1 秒的帧数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
p=base/'README.md'
src=p.read_text().split('## 2027-01-01 流式测试')[0].rstrip()+'\n'
p.write_text(src+intro+'\n'.join(rows)+'\n')
