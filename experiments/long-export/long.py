"""The 24-minute film with every AI step on: Stop at 20%, kill everything at 45%, crash a helper at 70%, resume each time."""
import subprocess, os, sys, signal, time, re, threading
H=os.path.dirname(os.path.abspath(__file__)); E=H+"/../w8/frozen/enhance.py"; PY=os.path.expanduser("~/video-enhance/venv/bin/python")
cmd=[PY,"-u",E,"--faster","--faces","--combine","--res","720","--out",H+"/film_out.mp4",H+"/film.mp4"]
log=open(H+"/long.log","a",buffering=1); mem=open(H+"/long_mem.csv","a",buffering=1)
def tree(root):
    rows=[l.split(None,3) for l in subprocess.run(["ps","-axo","pid=,ppid=,rss=,command="],capture_output=True,text=True).stdout.splitlines()]
    want={root}; grew=True
    while grew:
        new={int(r[0]) for r in rows if int(r[1]) in want}|want; grew=new!=want; want=new
    return [(int(r[0]),int(r[2]),r[3]) for r in rows if int(r[0]) in want]
plan=[("stop",20),("kill",45),("crash",70),(None,200)]
for action,at in plan:
    p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True,env={**os.environ,"PYTORCH_ENABLE_MPS_FALLBACK":"1"},
                       preexec_fn=lambda: signal.signal(signal.SIGINT,signal.default_int_handler))
    log.write(f"#### {time.ctime()} start, then {action} at {at}%\n"); going=[True]
    def watch():
        while going[0]:
            t=tree(p.pid); mem.write(f"{time.time():.0f},{sum(r for _,r,_ in t)//1024},"+";".join(f"{os.path.basename(c.split()[0])}{'-w' if 'worker' in c else ''}={r//1024}" for _,r,c in t)+"\n"); time.sleep(15)
    threading.Thread(target=watch,daemon=True).start()
    for line in p.stdout:
        log.write(line); m=re.search(r"frames \((\d+)%\)",line)
        if action and m and int(m[1])>=at:
            time.sleep(12)                       # somewhere inside the next part
            t=tree(p.pid); log.write(f"#### {time.ctime()} {action}: {[(a,c[-40:]) for a,_,c in t]}\n")
            if action=="stop": os.killpg(p.pid,signal.SIGINT)
            elif action=="kill": [os.kill(a,signal.SIGKILL) for a,_,_ in t]
            else: [os.kill(a,signal.SIGKILL) for a,_,c in t if "image-worker" in c]
            action=None
    code=p.wait(); going[0]=False; log.write(f"#### {time.ctime()} exit {code}\n")
    if code==0: break
subprocess.run([PY,H+"/verify.py",H+"/film_out.mp4","21600","2"],stdout=log,stderr=subprocess.STDOUT)
log.write("#### FINISHED\n")
