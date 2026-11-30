import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import xlogy
from scipy.optimize import brentq
from itertools import permutations,product
from pathlib import Path
import csv, json
F=Path(__file__).resolve().parents[1]/'figures'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','figure.figsize':(6.5,4),'figure.dpi':300,'font.size':12,'axes.labelsize':14,'legend.fontsize':10,'lines.linewidth':1.8,'axes.grid':True,'grid.alpha':.25,'grid.linestyle':'--','pdf.fonttype':42})
colors=['#0072B2','#B2182B','#009E73','#CC79A7','#E69F00']
P=[(0,)+p for p in permutations(range(1,4))]; I=(0,1,2,3); X=(0,2,1,3); Y=(0,3,1,2)
def B(u,w):
 a,b,c,d=u;e,f,g,h=w;return (a*e+b*f,a*f+b*e,c*g+d*h,c*h+d*g)
def h(q):
 q=np.clip(q,0,1);return -(xlogy(q,q)+xlogy(1-q,1-q))/np.log(2)
def metrics(w,k=1):
 w=np.asarray(w);s=np.sum(w,axis=-1);p=w/s[...,None];a,b,c,d=np.moveaxis(p,-1,0);corr=np.sort(np.abs(np.stack([a+b-c-d,a-b+c-d,a-b-c+d],axis=-1)),axis=-1);q=(1-corr[...,1:])/2;r=1-h(q[...,0])-h(q[...,1]);return r,s*np.maximum(r,0)/k
leaf=None
def node(a,b,p=I,q=I,o=I):return (a,b,p,q,o)
def size(t):return 1 if t is None else size(t[0])+size(t[1])
def depth(t):return 0 if t is None else 1+max(depth(t[0]),depth(t[1]))
def evaltree(t,v,eps=0,g=0,mu=0):
 if t is None:return np.array([1+3*v,1-v,1-v,1-v])/4
 a,b,p,q,o=t;u=evaltree(a,v,eps,g,mu);w=evaltree(b,v,eps,g,mu)
 def noise(z,t,wait):
  f=(1-eps if t is not None else 1)*np.exp(-mu*wait);return f*z+(1-f)*sum(z)/4
 u=noise(u,a,max(depth(a),depth(b))-depth(a));w=noise(w,b,max(depth(a),depth(b))-depth(b))
 z=np.array(B(u[list(p)],w[list(q)]));f=(1-g)**2;z=f*z+(1-f)*sum(u)*sum(w)/8
 return z[list(o)]
t2=node(None,None);t4=node(t2,t2,X,X);t6=node(t2,t4,X,Y);t10=node(t4,t6,Y,X);t8=node(t4,t4,Y,Y)
# exact integer DP; retain one witness per canonical tuple
S={1:{(5,1,1,1):None}}
for k in range(2,13):
 out={}
 for i in range(1,k//2+1):
  for u,a in S[i].items():
   for w,b in S[k-i].items():
    for p in P:
     for q in P:
      z=B(tuple(u[j] for j in p),tuple(w[j] for j in q));o=(0,)+tuple(sorted(range(1,4),key=lambda j:z[j]));key=tuple(z[j] for j in o)
      if key not in out:out[key]=node(a,b,p,q,o)
 S[k]=out
best={};rows=[]
for k,states in S.items():
 keys=list(states);r,R=metrics(np.array(keys,dtype=float)/8**k,k);idx=np.argmax(R);best[k]=states[keys[idx]];rows.append((k,len(keys),float(max(r)),float(R[idx])))
print(rows,flush=True)
(F.parent/"witnesses.json").write_text(json.dumps({k:best[k] for k in best},indent=2))
with open(F.parent/'enumeration.csv','w') as f: csv.writer(f).writerows([('k','states','max_unclipped_EUR','max_yield')]+rows)
def save(name):plt.tight_layout();plt.savefig(F/(name+'.pdf'),bbox_inches='tight');plt.close()
def line(x,y,i,label,**kw):plt.plot(x,y,color=colors[i%5],label=label,**kw)
vs=np.linspace(.465,.55,501)
def rate(t,v,**kw):return metrics(evaltree(t,v,**kw),size(t))[1]
for i,k in enumerate(range(8,13)):line(vs,[rate(best[k],v) for v in vs],i,f'{k} copies')
plt.axvline(.5,color='0.35',ls=':');plt.xlabel('Input visibility $v$');plt.ylabel('Key certificate / source pair');plt.legend();save('fig_fixed_candidates')
roots=[]
for a,b in zip(vs[:-1],vs[1:]):
 f=lambda v:rate(t10,v)-rate(t8,v)
 if f(a)*f(b)<0:roots.append(brentq(f,a,b))
print('10 vs 8 roots',roots, 'winners',[(v,max(range(8,13),key=lambda k:rate(best[k],v))) for v in [.48,.49,.495,.5,.505,.51,.52,.53]],flush=True)
plt.bar([x[0] for x in rows],[x[3] for x in rows],color=[colors[1] if x[0]==10 else colors[0] for x in rows]);plt.xlabel('Source pairs $k$');plt.ylabel('Maximum key certificate / source pair');save('fig_asymmetric_search')
mus=np.linspace(0,.04,61);gs=np.linspace(0,.012,61);A=np.array([[rate(t10,.5,g=g,mu=m)-rate(t8,.5,g=g,mu=m) for m in mus] for g in gs]);plt.contourf(mus,gs,A,levels=np.linspace(-max(abs(A.min()),abs(A.max())),max(abs(A.min()),abs(A.max())),21),cmap='RdBu_r');plt.colorbar(label='$R_{10}-R_8$');plt.contour(mus,gs,A,levels=[0],colors='k',linewidths=.8);plt.xlabel('Stage duration / memory lifetime $\\tau/T_m$');plt.ylabel('Local two-qubit depolarisation $g$');save('fig_schedule_noise')
axes=[I,X,(0,3,2,1)]
def bal(word,v,eps=0):
 p=np.array([1+3*v,1-v,1-v,1-v])/4;Pfull=pool=1
 for j,i in enumerate(word):
  if j:p=(1-eps)*p+eps/4
  perm=axes[i];z=np.array(B(p[list(perm)],p[list(perm)]))[list(perm)];n=sum(z);p=z/n;Pfull=Pfull**2*n;pool*=n/2
 r=metrics(p)[0];return r,Pfull*max(r,0)/2**len(word),pool*max(r,0)
words=[(0,),(0,1),(0,1,2),(0,1,2,0),(0,1,2,0,2)]
ks=[2**len(w) for w in words];thr=[brentq(lambda v:bal(w,v)[0],.34,.99) for w in words];plt.plot(ks,thr,'o-',color=colors[0]);plt.axhline(.5,ls=':',color='0.3');plt.xscale('log',base=2);plt.xticks(ks,ks);plt.xlabel('Source pairs');plt.ylabel('Positive EUR visibility threshold');save('fig_recurrence_thresholds')
for j,style,label in [(1,'o--','Complete blocks'),(2,'s-','Ideal pooling')]:line(ks,[max(bal(w,.5)[j],bal((0,0,1,2,0),.5)[j] if len(w)==5 else 0) if bal(w,.5)[j]>0 else np.nan for w in words],j,label,marker=style[0],ls=style[1:]);
plt.xscale('log',base=2);plt.yscale('log');plt.xticks(ks,ks);plt.xlabel('Source pairs');plt.ylabel('Key certificate / source pair');plt.legend();save('fig_memory_tradeoff')
vv=np.linspace(.40,.90,501);K=[1,2,4,8,16,32];choice=[]
for v in vv:
 p=np.array([[1+3*v,1-v,1-v,1-v]])/4;pf=np.ones(1);pool=np.ones(1);r=metrics(p)[0];vals=[(max(r),max(r.clip(0)),max(r.clip(0))) ]
 for l in range(1,6):
  zlist=[];nlist=[];flist=[];plist=[]
  for perm in P:
   inv=np.argsort(perm);a,b,c,d=p[:,perm].T;z=np.array([a*a+b*b,2*a*b,c*c+d*d,2*c*d]).T[:,inv];n=z.sum(1);zlist.append(z/n[:,None]);flist.append(pf**2*n);plist.append(pool*n/2)
  p=np.concatenate(zlist);pf=np.concatenate(flist);pool=np.concatenate(plist);r=metrics(p)[0];vals.append((max(r),max(pf*r.clip(0)/2**l),max(pool*r.clip(0))))
 vals=np.array(vals);positive=np.where(vals[:,0]>0)[0];choice.append([K[positive[0]] if len(positive) else np.nan,K[np.argmax(vals[:,1])] if max(vals[:,1])>0 else np.nan,K[np.argmax(vals[:,2])] if max(vals[:,2])>0 else np.nan])
for i,label in enumerate(['Minimum positive block','Complete-block optimum','Ideal-pooling optimum']):line(vv,np.array(choice)[:,i],i,label,drawstyle='steps-mid',ls=['-', '--',':'][i]);
plt.axvline(.5,color='0.3',ls=':');plt.yscale('log',base=2);plt.yticks(K,K);plt.xlabel('Input visibility $v$');plt.ylabel('Source pairs');plt.legend();save('fig_visibility_copy')
ee=np.linspace(0,.055,250)
for i,(t,label) in enumerate([(t8,'8 copies'),(t10,'10 copies')]):line(ee,[rate(t,.5,eps=e) or np.nan for e in ee],i,label)
line(ee,[bal(words[3],.5,e)[1] or np.nan for e in ee],2,'16 copies');plt.yscale('log');plt.xlabel('Intermediate depolarisation $\\epsilon$');plt.ylabel('Complete-block key / source pair');plt.legend();save('fig_noise_robustness')
vv=np.linspace(0,1,301)
for i,n in enumerate([1,3,5]):line(vv,1-2*h((1-vv**n)/2),i,f'$n={n}$')
plt.axvspan(0,.5,color='0.85',alpha=.5);plt.axhline(0,color='0.3',ls=':');plt.xlabel('Input visibility $v$');plt.ylabel('Unclipped EUR certificate');plt.legend();save('fig_werner_parity')
a=np.linspace(0,1,301);v=.90236;q=a*(1-v)/2;t=1-a;c=a*v/np.sqrt(2)
line(a,h(q),0,'Single copy');line(a,h(2*q*(1-q)),1,'Two-copy XOR');line(a,h(2*q*(1-q))-h(q),2,'Difference');plt.xlabel('Flagged weight $\\alpha$');plt.ylabel('Error correction (bits)');plt.legend();save('fig_flagged_family')
line(a,2*t+4*c,0,'Single copy');line(a,2*t*t+8*t*c+2*c*c,1,'Two-copy XOR');plt.xlabel('Flagged weight $\\alpha$');plt.ylabel('CHSH expression');plt.legend();save('fig_flagged_chsh')
fig,ax=plt.subplots(figsize=(6.5,3.5));ax.axis('off')
def draw(t,x0,x1,y):
 x=(x0+x1)/2
 if t is None:ax.text(x,y,'1',ha='center',va='center',bbox=dict(boxstyle='circle',fc='white',ec=colors[0]));return x,y
 a,b,*_=t;split=x0+(x1-x0)*size(a)/size(t);l=draw(a,x0,split,y-1);r=draw(b,split,x1,y-1)
 for xx,yy in (l,r):ax.plot([xx,x],[yy+.16,y-.17],color='0.4',lw=1)
 ax.text(x,y,str(size(t)),ha='center',va='center',bbox=dict(boxstyle='round,pad=.3',fc='white',ec=colors[1] if size(t)==10 else colors[0]));return x,y
draw(t10,0,10,4);ax.set_xlim(-.2,10.2);ax.set_ylim(-.5,4.6);save('fig_ten_copy_tree')
print('branches',[(size(t),evaltree(t,.5)/sum(evaltree(t,.5)),sum(evaltree(t,.5)),metrics(evaltree(t,.5),size(t))) for t in [t2,t4,t6,t8,t10]],flush=True)

def early(t,v):
 if t is None:return 1.,1.
 a,b,*_=t;cl,pl=early(a,v);cr,pr=early(b,v);return min(cl+pl*cr,cr+pr*cl),sum(evaltree(t,v))
for t in (t8,t10):
 c,p=early(t,.5);print('early',size(t),c,p,rate(t,.5)*size(t)/c)
print('ten onset',brentq(lambda v:metrics(evaltree(t10,v),10)[0],.45,.5))
for g in (0,.001,.002,.003,.004):
 print('noise',g,[(m,rate(t8,.5,g=g,mu=m),rate(t10,.5,g=g,mu=m)) for m in (0,.005,.01,.02)])
