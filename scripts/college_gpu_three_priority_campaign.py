#!/usr/bin/env python3
"""Non-destructive G5/G7/G3 college-GPU campaign for CUDA-Q 0.17.

G5: expand multi-backend comparison at 8q and 12q (observe + 1000-shot sample).
G7: recover only fusion-10 random and chemistry_proxy, each isolated in a
    subprocess with a hard timeout; compare against preserved automatic/fusion-4.
G3: extend NVIDIA FP32 GHZ statevector boundary from 28q to 29q, then 30q
    only if the conservative free-VRAM guard passes.

All outputs are timestamped under benchmarks/results/raw/college_completion
and experiments/college_gpu_three_priority. Existing results are read-only.
"""
import argparse, csv, gc, json, math, os, statistics, subprocess, sys, threading, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import cudaq

ROOT = Path(__file__).resolve().parents[1]
STAMP = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
RAW = ROOT / 'benchmarks/results/raw/college_completion'
EXP = ROOT / 'experiments/college_gpu_three_priority'
RAW.mkdir(parents=True, exist_ok=True)
EXP.mkdir(parents=True, exist_ok=True)

# ----------------------------- shared helpers -----------------------------
def utc(): return datetime.now(timezone.utc).isoformat()
def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    print(f'SAVED {path.relative_to(ROOT)}', flush=True)
def gpu_info():
    cmd = ['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,power.draw','--format=csv,noheader,nounits']
    line = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    vals = [x.strip() for x in line.split(',')]
    return {'used_mib':float(vals[0]),'total_mib':float(vals[1]),'util_pct':float(vals[2]),'power_w':float(vals[3])}
def med(xs): return float(statistics.median(xs)) if xs else None

# ----------------------------- G5 kernels ---------------------------------
@cudaq.kernel
def ghz_state(n: int):
    q = cudaq.qvector(n); h(q[0])
    for i in range(n-1): x.ctrl(q[i], q[i+1])
@cudaq.kernel
def ghz_sample(n: int):
    q = cudaq.qvector(n); h(q[0])
    for i in range(n-1): x.ctrl(q[i], q[i+1])
    mz(q)
@cudaq.kernel
def qft_state(n: int):
    q = cudaq.qvector(n)
    for i in range(n):
        ry(0.07*(i+1), q[i]); h(q[i])
        for j in range(i+1,n): r1.ctrl(math.pi/(2**(j-i)), q[j], q[i])
    for i in range(n//2): swap(q[i],q[n-1-i])
@cudaq.kernel
def qft_sample(n: int):
    q = cudaq.qvector(n)
    for i in range(n):
        ry(0.07*(i+1), q[i]); h(q[i])
        for j in range(i+1,n): r1.ctrl(math.pi/(2**(j-i)), q[j], q[i])
    for i in range(n//2): swap(q[i],q[n-1-i])
    mz(q)
@cudaq.kernel
def random_state(n: int):
    q = cudaq.qvector(n)
    for i in range(n): h(q[i])
    for layer in range(3):
        for i in range(n):
            ry(0.13*(layer+1)*(i+1),q[i]); rz(0.071*(layer+1)*(i+1),q[i])
        for i in range(n-1): x.ctrl(q[i],q[i+1])
        if layer % 2 == 0: x.ctrl(q[n-1],q[0])
@cudaq.kernel
def random_sample(n: int):
    q = cudaq.qvector(n)
    for i in range(n): h(q[i])
    for layer in range(3):
        for i in range(n):
            ry(0.13*(layer+1)*(i+1),q[i]); rz(0.071*(layer+1)*(i+1),q[i])
        for i in range(n-1): x.ctrl(q[i],q[i+1])
        if layer % 2 == 0: x.ctrl(q[n-1],q[0])
    mz(q)
@cudaq.kernel
def chemistry_state(n: int):
    q = cudaq.qvector(n)
    for i in range(n//2): x(q[i])
    for layer in range(2):
        for i in range(n): ry(0.11*(layer+1)*(i+1),q[i])
        for i in range(0,n-1,2): x.ctrl(q[i],q[i+1])
        for i in range(1,n-1,2): x.ctrl(q[i],q[i+1])
        x.ctrl(q[n-1],q[0])
@cudaq.kernel
def chemistry_sample(n: int):
    q = cudaq.qvector(n)
    for i in range(n//2): x(q[i])
    for layer in range(2):
        for i in range(n): ry(0.11*(layer+1)*(i+1),q[i])
        for i in range(0,n-1,2): x.ctrl(q[i],q[i+1])
        for i in range(1,n-1,2): x.ctrl(q[i],q[i+1])
        x.ctrl(q[n-1],q[0])
    mz(q)

G5_WORKLOADS = {
 'ghz':(ghz_state,ghz_sample), 'qft':(qft_state,qft_sample),
 'random':(random_state,random_sample), 'chemistry_proxy':(chemistry_state,chemistry_sample)}

def run_g5():
    backends = ['nvidia','tensornet','tensornet-mps']
    widths = [8,12]
    rows=[]
    print('\n===== G5: MULTI-BACKEND WIDTH EXPANSION =====', flush=True)
    for backend in backends:
      for n in widths:
       try:
        cudaq.set_target(backend)
       except Exception as e:
        rows.append({'backend':backend,'qubits':n,'workload':'ALL','operation':'target_init','status':'fail','error':repr(e)})
        print(f'G5 unavailable {backend}: {e}',flush=True); break
       for name,(state_kernel,sample_kernel) in G5_WORKLOADS.items():
        for op,kernel in [('observe',state_kernel),('sample',sample_kernel)]:
         print(f'[G5] {backend} {n}q {name} {op}',flush=True)
         rec={'backend':backend,'qubits':n,'workload':name,'operation':op,'status':'fail','warmups':1,'repetitions':3}
         try:
          rec['gpu_memory_before']=gpu_info()
          fn=lambda: cudaq.observe(kernel,n,cudaq.spin.z(0)).expectation() if op=='observe' else cudaq.sample(kernel,n,shots_count=1000)
          first=fn()
          times=[]; vals=[]
          for _ in range(3):
           t=time.perf_counter(); out=fn(); times.append((time.perf_counter()-t)*1000)
           if op=='observe': vals.append(float(out))
           else:
            counts=out.counts; shots=sum(counts.values())
            if shots!=1000: raise RuntimeError(f'Expected 1000 shots, got {shots}')
            vals.append({'total_shots':shots,'unique_bitstrings':len(counts)})
          rec.update({'status':'pass','runtime_ms':times,'median_runtime_ms':med(times),'mean_runtime_ms':statistics.mean(times),'outputs':vals,'shots':1000 if op=='sample' else None,'gpu_memory_after':gpu_info(),'timing_scope':'end-to-end CUDA-Q observe/sample call'})
         except Exception as e: rec['error']=repr(e)
         rows.append(rec)
         print(f"  {rec['status']} median={rec.get('median_runtime_ms')}ms",flush=True)
         gc.collect()
    accuracy=[]
    for n in widths:
      for name in G5_WORKLOADS:
       ref=next((r for r in rows if r.get('backend')=='nvidia' and r.get('qubits')==n and r.get('workload')==name and r.get('operation')=='observe' and r.get('status')=='pass'),None)
       if ref:
        refv=ref['outputs']
        for r in rows:
         if r.get('qubits')==n and r.get('workload')==name and r.get('operation')=='observe' and r.get('status')=='pass':
          accuracy.append({'backend':r['backend'],'qubits':n,'workload':name,'max_abs_expectation_difference_vs_nvidia':max(abs(a-b) for a,b in zip(r['outputs'],refv))})
    payload={'experiment':'G5 expanded multi-backend comparison','generated_utc':utc(),'cudaq_version':str(cudaq.__version__),'backends':backends,'widths':widths,'warmups':1,'repetitions':3,'shots':1000,'expectation_accuracy_vs_nvidia':accuracy,'results':rows,'limitations':['Widths are 8 and 12 qubits only in this bounded campaign.','Timing is end-to-end CUDA-Q API timing, not isolated device-kernel timing.','GPU memory is shared whole-device state and not process-exclusive.']}
    save_json(RAW/f'g5_backend_expansion_{STAMP}.json',payload)
    cols=['backend','qubits','workload','operation','status','median_runtime_ms','mean_runtime_ms','error']
    with (RAW/f'g5_backend_expansion_{STAMP}.csv').open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows({k:r.get(k) for k in cols} for r in rows)
    return payload

# ----------------------------- G7 fusion ----------------------------------
def fusion_worker(label, fusion, workload, output):
    # Isolated process: fusion env must be set before importing CUDA-Q.
    if fusion=='default': os.environ.pop('CUDAQ_FUSION_MAX_QUBITS',None)
    else: os.environ['CUDAQ_FUSION_MAX_QUBITS']=fusion
    import numpy as _np
    @cudaq.kernel
    def ghz20():
      q=cudaq.qvector(20); h(q[0])
      for i in range(19): x.ctrl(q[i],q[i+1])
    @cudaq.kernel
    def random20():
      q=cudaq.qvector(20)
      for i in range(20): h(q[i])
      for layer in range(8):
       for i in range(20): ry(0.13*(layer+1)*(i+1),q[i]); rz(0.07*(layer+1)*(i+1),q[i])
       for i in range(19): x.ctrl(q[i],q[i+1])
       if layer%2==0: x.ctrl(q[19],q[0])
    @cudaq.kernel
    def chemistry20():
      q=cudaq.qvector(20)
      for i in range(10): x(q[i])
      for layer in range(6):
       for i in range(20): ry(0.11*(layer+1)*(i+1),q[i])
       for i in range(0,19,2): x.ctrl(q[i],q[i+1])
       for i in range(1,18,2): x.ctrl(q[i],q[i+1])
       x.ctrl(q[19],q[0])
    @cudaq.kernel
    def qft20():
      q=cudaq.qvector(20)
      for i in range(20):
       ry(0.17*(i+1),q[i]); h(q[i])
       for j in range(i+1,20): r1.ctrl(math.pi/(2**(j-i)),q[j],q[i])
      for i in range(10): swap(q[i],q[19-i])
    kernels={'random':random20,'chemistry_proxy':chemistry20,'ghz':ghz20,'qft':qft20}
    cudaq.set_target('nvidia')
    k=kernels[workload]
    cudaq.observe(k,cudaq.spin.z(0)).expectation() # compile/warmup
    ts=[]; ex=[]
    for _ in range(5):
      t=time.perf_counter(); v=float(cudaq.observe(k,cudaq.spin.z(0)).expectation()); ts.append((time.perf_counter()-t)*1000); ex.append(v)
    st=cudaq.get_state(k).to_numpy(); norm=float(_np.vdot(st,st).real)
    save_json(Path(output),{'fusion_label':label,'fusion_value':fusion,'workload':workload,'qubits':20,'warmups':1,'repetitions':5,'runtime_ms':ts,'median_runtime_ms':med(ts),'mean_runtime_ms':statistics.mean(ts),'mean_expectation':statistics.mean(ex),'state_norm':norm,'normalization_pass':abs(norm-1)<1e-4,'status':'pass' if abs(norm-1)<1e-4 else 'warning','generated_utc':utc()})

def run_g7(timeout_s):
    print('\n===== G7: FUSION-10 RECOVERY (TIME-BOUNDED) =====',flush=True)
    existing_path=ROOT/'benchmarks/results/raw/task4_gate_fusion_all.json'
    if not existing_path.exists():
      print('G7 skipped: existing fusion comparison JSON not found.',flush=True); return {'status':'skipped_no_baseline'}
    old=json.loads(existing_path.read_text())
    baseline={}
    for r in old.get('results',[]):
      if r.get('fusion_label') in ('automatic','fusion_4') and r.get('workload') in ('random','chemistry_proxy'):
       baseline[(r['fusion_label'],r['workload'])]=r.get('median_runtime_ms')
    out=[]
    for workload in ('random','chemistry_proxy'):
      dest=RAW/f'g7_fusion10_{workload}_{STAMP}.json'
      cmd=[sys.executable,str(Path(__file__).resolve()),'--g7-worker','--label','fusion_10','--fusion','10','--workload',workload,'--output',str(dest)]
      print(f'[G7] fusion-10 {workload}, hard timeout {timeout_s}s',flush=True)
      try:
       env=os.environ.copy(); env['CUDAQ_FUSION_MAX_QUBITS']='10'
       p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,timeout=timeout_s,env=env)
       print(p.stdout[-2500:],flush=True)
       if p.returncode!=0: raise RuntimeError(f'worker exit {p.returncode}: {p.stderr[-1200:]}')
       rec=json.loads(dest.read_text()); rec['status']='pass' if rec.get('status')=='pass' else rec.get('status','warning')
      except subprocess.TimeoutExpired:
       rec={'fusion_label':'fusion_10','fusion_value':'10','workload':workload,'qubits':20,'status':'timeout','timeout_seconds':timeout_s,'note':'Stopped by campaign timeout; no timing result recorded.'}
       print(f'[G7] TIMEOUT {workload}; proceeding to next priority.',flush=True)
      except Exception as e:
       rec={'fusion_label':'fusion_10','fusion_value':'10','workload':workload,'qubits':20,'status':'fail','error':repr(e)}
      rec['automatic_median_runtime_ms']=baseline.get(('automatic',workload))
      rec['fusion4_median_runtime_ms']=baseline.get(('fusion_4',workload))
      rec['comparison_note']='Compare recovered fusion-10 median only if status=pass; baseline values are read from preserved original results.'
      out.append(rec)
    payload={'experiment':'G7 fusion-10 missing-measurement recovery','generated_utc':utc(),'timeout_per_workload_seconds':timeout_s,'results':out,'source_baseline':str(existing_path.relative_to(ROOT)),'baseline_preserved':True}
    save_json(EXP/f'g7_recovery_{STAMP}.json',payload)
    return payload

# ----------------------------- G3 extension -------------------------------
@cudaq.kernel
def ghz_n(n:int):
    q=cudaq.qvector(n); h(q[0])
    for i in range(n-1): cx(q[i],q[i+1])
class GPUSampler:
    def __init__(self): self.stop_event=threading.Event(); self.samples=[]
    def loop(self):
      while not self.stop_event.is_set():
       try: self.samples.append({'t':time.monotonic(),**gpu_info()})
       except Exception: pass
       self.stop_event.wait(0.1)
    def start(self): self.thread=threading.Thread(target=self.loop,daemon=True); self.thread.start()
    def stop(self): self.stop_event.set(); self.thread.join()
def run_g3():
    print('\n===== G3: GPU MEMORY BOUNDARY EXTENSION =====',flush=True)
    cudaq.set_target('nvidia',option='fp32')
    baseline=gpu_info(); total=baseline['total_mib']; used=baseline['used_mib']
    reserve=max(0.20*total,4096.0)
    rows=[]
    for n in (29,30):
      current=gpu_info(); free=current['total_mib']-current['used_mib']; state_mib=(2**n*8)/(1024**2)
      estimated_peak=1.5*state_mib
      if free-estimated_peak < reserve:
       rows.append({'qubits':n,'status':'skipped_vram_guard','free_before_mib':free,'theoretical_statevector_mib':state_mib,'conservative_estimated_additional_mib':estimated_peak,'required_reserve_mib':reserve})
       print(f'[G3] SKIP {n}q: free {free:.0f} MiB, estimated {estimated_peak:.0f} MiB, reserve {reserve:.0f} MiB',flush=True)
       break
      print(f'[G3] Starting {n}q; statevector={state_mib:.0f} MiB; free={free:.0f} MiB',flush=True)
      sampler=GPUSampler(); sampler.start(); times=[]; norms=[]; status='success'; error=None
      try:
       for _ in range(1):
        st=cudaq.get_state(ghz_n,n); del st; gc.collect()
       for _ in range(3):
        t=time.perf_counter(); st=cudaq.get_state(ghz_n,n); arr=st.to_numpy(); times.append(time.perf_counter()-t); norms.append(float(np.linalg.norm(arr))); del arr,st; gc.collect()
      except Exception as e:
       status='failed'; error=repr(e)
      finally: sampler.stop()
      peak=max((s['used_mib'] for s in sampler.samples),default=None)
      rows.append({'qubits':n,'status':status,'error':error,'precision':'fp32','warmups':1,'repetitions':len(times),'runtime_seconds':times,'runtime_median_seconds':med(times),'runtime_mean_seconds':statistics.mean(times) if times else None,'state_norms':norms,'minimum_state_norm':min(norms) if norms else None,'theoretical_statevector_mib':state_mib,'baseline_memory_used_mib':used,'observed_peak_memory_used_mib':peak,'observed_memory_increase_over_baseline_mib':peak-used if peak is not None else None,'telemetry_samples':len(sampler.samples),'telemetry_scope':'whole GPU device; 100ms polling'})
      print(f'[G3] {n}q {status}; median={med(times)}s; peak={peak} MiB',flush=True)
      if status!='success': break
    payload={'experiment':'G3 statevector boundary extension','generated_utc':utc(),'target':'nvidia','precision':'fp32','baseline':baseline,'tested_qubits':[29,30],'minimum_free_vram_reserve_mib':reserve,'results':rows,'interpretation':'Largest successful tested size is not proof of absolute hardware ceiling. A skipped size is not a failure.'}
    save_json(EXP/f'g3_boundary_extension_{STAMP}.json',payload)
    return payload

# -------------------------------- main -------------------------------------
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--g7-timeout',type=int,default=120,help='Hard timeout in seconds for each fusion-10 workload (default 120).')
    ap.add_argument('--skip-g7',action='store_true',help='Skip the potentially slow fusion-10 recovery.')
    ap.add_argument('--g7-worker',action='store_true',help=argparse.SUPPRESS)
    ap.add_argument('--label',default='fusion_10'); ap.add_argument('--fusion',default='10'); ap.add_argument('--workload',default='random'); ap.add_argument('--output',default='')
    a=ap.parse_args()
    if a.g7_worker:
      fusion_worker(a.label,a.fusion,a.workload,a.output); return
    print('CUDA-Q',cudaq.__version__,'| campaign',STAMP,flush=True)
    report={'generated_utc':utc(),'stamp':STAMP}
    try: report['G5']=run_g5()
    except Exception as e: report['G5']={'status':'campaign_error','error':repr(e)}
    try: report['G3']=run_g3()
    except Exception as e: report['G3']={'status':'campaign_error','error':repr(e)}
    if not a.skip_g7:
      try: report['G7']=run_g7(a.g7_timeout)
      except Exception as e: report['G7']={'status':'campaign_error','error':repr(e)}
    else: report['G7']={'status':'skipped_by_user'}
    save_json(EXP/f'campaign_summary_{STAMP}.json',report)
    print('\nCAMPAIGN FINISHED. Existing experiment files were not overwritten.',flush=True)

if __name__=='__main__': main()
