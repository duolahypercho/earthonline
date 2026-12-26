"""Run one isolated sandbox renderer after the existing GPU preflight."""
import argparse,fcntl,os,signal,sys,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'pov/look/scripts'))
from run_stage2_exam import wait_for_shared_gpu_clear
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--wait',type=float,default=1.)
    ap.add_argument('--creator',action='store_true')
    ap.add_argument('args',nargs=argparse.REMAINDER)
    opt=ap.parse_args()
    if not opt.args or opt.args[0]!='--': ap.error("expected -- followed by street_frame options")
    if '--check-only' not in opt.args:
        # Hold the same local lease as the offline renderer while the
        # native player is on screen. Wait once, without polling the lock.
        if opt.wait<=0: ap.error('--wait must be positive')
        lease=(root/'render'/'.render.lock').open('a')
        def timeout(*_):
            raise TimeoutError("local sandbox is rendering")
        before=time.monotonic()
        previous=signal.signal(signal.SIGALRM,timeout)
        try:
            signal.setitimer(signal.ITIMER_REAL,opt.wait)
            try: fcntl.flock(lease,fcntl.LOCK_EX)
            finally:
                signal.setitimer(signal.ITIMER_REAL,0)
                signal.signal(signal.SIGALRM,previous)
        except TimeoutError:
            print('Preflight busy, local sandbox is rendering',flush=True)
            return 75
        left=max(.05,opt.wait-(time.monotonic()-before))
        try:
            guard=wait_for_shared_gpu_clear(poll_s=min(15.,left),max_wait_s=left)
            print("Preflight passed",guard['waited_s'],flush=True)
        except RuntimeError as err:
            print("Preflight busy, deferred",str(err).split('procs=')[0],flush=True)
            return 75
    now=time.monotonic()
    native = root / ('creator/native' if opt.creator else 'native')
    if opt.creator:
        local = root/'creator/external/people'
        if (local/'LICENSES.md').is_file():
            os.environ.setdefault('EO_PEOPLE_ROOT', str(local))
    code=subprocess.call([str(native/'target/release/examples/street_frame'),*opt.args[1:]],cwd=native)
    print('Native sandbox',code,round(time.monotonic()-now,3),'s',flush=True)
    return code
if __name__=='__main__':sys.exit(main())
