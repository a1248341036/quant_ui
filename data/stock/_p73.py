import io
p='data/stock/ens9_etf_only.py'
s=io.open(p,encoding='utf-8').read()
old="SH = np.array([DISC.get(k, 0.0) / TD - MU[I[k]] for k in LEGS])"
new="SH = np.array([0.0 if k in NO_DISC else DISC.get(k, 0.0) / TD - MU[I[k]] for k in LEGS])"
assert old in s
s=s.replace(old,new,1)
old2="""    print('  %-5s %-26s 历史 %6.2f%%   折价 %4.1f%%   carry %+6.2fpp' % (
        k, NAME[k], MU[I[k]] * TD * 100, DISC.get(k, 0.0) * 100,
        (DISC.get(k, 0.0) / TD - MU[I[k]]) * TD * 100))"""
new2="""    _d = None if k in NO_DISC else DISC.get(k, 0.0)
    print('  %-5s %-26s 历史 %6.2f%%   折价 %-6s   carry %+6.2fpp' % (
        k, NAME[k], MU[I[k]] * TD * 100,
        '不打折' if _d is None else '%.1f%%' % (_d * 100),
        (0.0 if _d is None else _d / TD - MU[I[k]]) * TD * 100))"""
assert old2 in s
s=s.replace(old2,new2,1)
with io.open(p,'w',encoding='utf-8',newline='\n') as f: f.write(s)
print('patched')
