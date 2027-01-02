import json,sys,statistics as s
for fn in sys.argv[1:]:
 x=json.load(open(fn));ts=x["commit_latency_ms"];print(fn,'median',round(s.median(ts),2),'worst',max(ts),'late',sum(t>1000 for t in ts),'outputs',x['output_digest'][:10], 'kv',x['kv'][-1], 'unfinished',x['unfinished'])
 print('calls',[(c['unit'],c['call']) for c in x['calls']][:4])
 print('times',[(q[0].split('.')[-1],q[1],q[2]) for q in x['timing'] if q[0].endswith(('.done','.begin'))][:8], 'lead',max(v or 0 for v in x['av_submit_lead_ms']),'frames',ts[:16])
