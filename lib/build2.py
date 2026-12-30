#!/usr/bin/env python3
"""build2.py FOLDER JOBS DIR... (like build.py, for the module folders DIR...)   (on the Lean machine) compiles every changed module of FOLDER in parallel, following the import lines; a module is compiled again when its
source, its options or one of its own imports changed.  Writes FOLDER/build/summary.txt: module, exit code, seconds.  Last line: ALL OK or FAILED."""
import sys,os,re,glob,subprocess,time,hashlib,json
d=os.path.expanduser(sys.argv[1]); J=int(sys.argv[2]); DIRS=sys.argv[3:]; os.chdir(d); src={f[:-5]:open(f).read() for D in DIRS for f in glob.glob(D+'/*.lean') if not re.search('Try|Show',f)}
dep={m:[x.replace('.','/') for x in re.findall(r'^import (\S+)',s,re.M) if x.replace('.','/') in src] for m,s in src.items()}; T0=time.time()
def h(m,memo={}):
    if m not in memo: memo[m]=hashlib.sha256((src[m]+''.join(h(x) for x in sorted(dep[m]))).encode()).hexdigest()
    return memo[m]
st='build/state.json'; old=json.load(open(st)) if os.path.exists(st) else {}; done={m for m in src if old.get(m)==h(m) and os.path.exists(f'build/{m}.olean')}; todo=set(src)-done; run={}; res=[]; bad=set()
for m in todo:
    for e in ('.olean','.ilean','.rc'):
        if os.path.exists(f'build/{m}{e}'): os.remove(f'build/{m}{e}')
print(len(done),'up to date,',len(todo),'to compile',flush=True); slow=lambda m:-len(src[m])
while todo or run:
    for m in sorted([m for m in todo if all(x in done for x in dep[m])],key=slow):
        if len(run)>=J: break
        todo.discard(m); os.makedirs(os.path.dirname(f'build/{m}'),exist_ok=True); run[m]=(subprocess.Popen(['lean','-DmaxHeartbeats=400000','-o',f'build/{m}.olean','-i',f'build/{m}.ilean',f'{m}.lean'],stdout=open(f'build/{m}.log','w'),stderr=subprocess.STDOUT),time.time())
    if not run: break
    time.sleep(0.2)
    for m,(p,t) in list(run.items()):
        if p.poll() is not None:
            del run[m]; res.append((m,p.returncode,time.time()-t))
            if p.returncode==0: done.add(m); old[m]=h(m)
            else: bad.add(m); print('FAILED',m,flush=True); print(open(f'build/{m}.log').read()[:3000],flush=True)
json.dump(old,open(st,'w')); skipped=sorted(todo)
with open('build/summary.txt','w') as f:
    for r in sorted(res,key=lambda r:-r[2]): f.write('%s rc %d %.0f s\n'%r)
    f.write('not started: '+' '.join(skipped)+'\n'); f.write('ALL OK\n' if not bad and not skipped and len(done)==len(src) else 'FAILED\n')
print(open('build/summary.txt').read()[-400:],'%.0f s in all, %d of %d modules have a compiled file'%(time.time()-T0,len(done),len(src)))
