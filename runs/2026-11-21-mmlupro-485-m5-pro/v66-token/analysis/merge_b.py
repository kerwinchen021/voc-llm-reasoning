import json
rows=[]; gate=[]
for f in (0,1):
    d=json.load(open(f'v66/V66b_f{f}.json')); rows+=[r for r in d['rows'] if not r[0].startswith('PG-')]; gate+=d['gate_use']
    p=json.load(open(f'v66/PG_f{f}.json')); rows+=p['rows']
json.dump(dict(rows=rows,gate_use=gate),open('v66/V66b_merged_rows.json','w'))
print(len(rows))
