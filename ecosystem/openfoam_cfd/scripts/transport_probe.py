#!/usr/bin/env python3
import argparse, json, socket, struct, time
p=argparse.ArgumentParser();p.add_argument('--stop',action='store_true');p.add_argument('--host');a=p.parse_args()
hosts=[a.host] if a.host else ['127.0.0.1',__import__('subprocess').check_output(['bash','-c',"ip route | awk '/default/{print $3;exit}'"],text=True).strip()]
results=[]
for host in hosts:
 try:
  s=socket.create_connection((host,19070),timeout=3);s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
  samples=[]
  for _ in range(1 if a.stop else 100):
   t=time.perf_counter_ns();s.sendall(struct.pack('<6I',0x414d4758,1,3 if a.stop else 4,0,0,0));reply=s.recv(4)
   if reply!=b'\0'*4:raise RuntimeError('invalid reply')
   samples.append((time.perf_counter_ns()-t)/1000)
  s.close();results.append({'host':host,'success':True,'rtt_us_median':sorted(samples)[len(samples)//2],'rtt_us_min':min(samples)})
 except Exception as e:results.append({'host':host,'success':False,'error':str(e)})
print(json.dumps(results,indent=2))
if not any(r['success'] for r in results):raise SystemExit(1)
