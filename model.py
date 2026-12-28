import numpy as np,torch,torch.nn as nn,json,random,os
from pathlib import Path as P
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
def seed(i):
 random.seed(i);np.random.seed(i);torch.manual_seed(i)
def features(x,hand=107):
 # raw value (x,y) in image coordinates. 21 landmarks for each hand
 x=x.astype('f');sh=x[:,11:13,:2];mid=sh.mean(1)
 s=np.linalg.norm(sh[:,0]-sh[:,1],axis=-1)
 arms=[]
 for i in range(2):
  h=x[:,hand+21*i:hand+21*(i+1),:2]
  w=h[:,0]; rel=h-w[:,None]
  palm=np.linalg.norm(rel[:,[5,9,13,17]],axis=-1).max(1)
  ok=(s>.02)&(palm>.001)&(palm>.04*s)&(palm<1.7*s)
  vec=rel[:,1:]/np.maximum(palm[:,None,None],1e-5)
  center=(w-mid)/np.maximum(s[:,None],.01)
  v=np.column_stack([np.ones(len(h)),center,palm/np.maximum(s,.01),vec.reshape(len(x),40)])
  v[~ok]=0
  arms.append(v)
 return np.nan_to_num(np.hstack(arms).astype('f')).clip(-3,3)
def trim(x):
 a=np.where((x[:,0]+x[:,44])>0)[0]
 if not len(a):return x[:0]
 return x[a[0]:a[-1]+1]
def model(k,width=64):
 layers=[];last=88
 for w,l,d in [(width,1,1),(width,3,1),(width,5,1),(width,3,2),(width,3,4)]:
  layers.extend([nn.Conv1d(last,w,l,dilation=d,padding=d*(l//2),bias=False),nn.BatchNorm1d(w),nn.ReLU(),nn.Dropout(.14)])
  last=w
 layers.append(nn.Conv1d(last,k,1))
 return nn.Sequential(*layers)
def export(net,name):
 import base64
 out=[]
 net.eval()
 for i in range(0,len(net),4):
  l=net[i]
  if i!=len(net)-1:l=torch.nn.utils.fusion.fuse_conv_bn_eval(l,net[i+1])
  w=l.weight.detach().numpy().transpose(0,2,1);b=l.bias.detach().numpy()
  scales=np.maximum(np.max(np.abs(w),axis=(1,2)),1e-6)/127.
  q=np.rint(w/scales[:,None,None]).astype('i1')
  enc=lambda x:base64.b64encode(x.tobytes()).decode()
  out.append([l.in_channels,l.out_channels,l.kernel_size[0],l.dilation[0],enc(q),enc(scales),enc(b)])
 P(name+'.json').write_text(json.dumps(out,separators=(',',':')))
def augment(x):
 v=x.copy()
 dx,dy=np.random.normal(0,.055,2)
 for j in [0,44]:
  ok=v[:,j]>0
  z=v[:,j:j+44]
  z[ok,1]+=dx; z[ok,2]+=dy
  z[:,1:4]*=np.random.uniform(.85,1.15,3)
  z[:,4::2]*=np.random.uniform(.86,1.14)
  z[:,5::2]*=np.random.uniform(.86,1.14)
  z[ok,1:]+=np.random.normal(0,.025,(sum(ok),43)).astype('f')
  if random.random()<.24:
   a=random.randrange(len(v)); z[a:a+random.randint(1,3)]=0
 return v
