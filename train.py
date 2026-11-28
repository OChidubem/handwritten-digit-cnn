import json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent/'results'; OUT.mkdir(exist_ok=True)
random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(2)
X,y=load_digits(return_X_y=True); X=X.reshape(-1,1,8,8).astype('float32')/16
trainval,test=train_test_split(np.arange(len(y)),test_size=.2,random_state=42,stratify=y)
train,val=train_test_split(trainval,test_size=.125,random_state=42,stratify=y[trainval])
assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
x=torch.tensor(X); t=torch.tensor(y,dtype=torch.long)
loader=DataLoader(TensorDataset(x[train],t[train]),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(42))
model=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(256,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,10))
opt=torch.optim.Adam(model.parameters(),lr=.001); lossfn=nn.CrossEntropyLoss()
def evaluate(ids):
    model.eval()
    with torch.no_grad():
        logits=model(x[ids]); return lossfn(logits,t[ids]).item(), (logits.argmax(1)==t[ids]).float().mean().item(),logits.softmax(1).numpy()
history=[]; best=-1
for epoch in range(1,21):
    model.train(); total=correct=0; running=0
    for a,b in loader:
        opt.zero_grad(); z=model(a); loss=lossfn(z,b); loss.backward(); opt.step()
        running+=loss.item()*len(b); correct+=(z.argmax(1)==b).sum().item(); total+=len(b)
    vl,va,_=evaluate(val); row=dict(epoch=epoch,train_loss=running/total,train_accuracy=correct/total,val_loss=vl,val_accuracy=va); history.append(row)
    print(f'{epoch:02d} train loss {running/total:.4f} acc {correct/total:.4f} | val loss {vl:.4f} acc {va:.4f}',flush=True)
    if va>best:
        best=va; best_epoch=epoch; torch.save(model.state_dict(),OUT/'model.pt')
model.load_state_dict(torch.load(OUT/'model.pt',weights_only=True)); tl,ta,p=evaluate(test); pred=p.argmax(1); cm=confusion_matrix(y[test],pred,labels=range(10)); report=classification_report(y[test],pred,output_dict=True,zero_division=0)
metrics=dict(samples={'train':len(train),'validation':len(val),'test':len(test)},best_epoch=best_epoch,test_loss=tl,test_accuracy=ta,correct=int((pred==y[test]).sum()),parameters=sum(q.numel() for q in model.parameters()),class_counts=np.bincount(y).tolist(),confusion_matrix=cm.tolist(),classification_report=report,history=history)
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2)); np.savez(OUT/'split_indices.npz',train=train,val=val,test=test)
np.savetxt(OUT/'predictions.csv',np.column_stack([test,y[test],pred,p.max(1)]),delimiter=',',header='sample_index,true,predicted,confidence',comments='',fmt=['%d','%d','%d','%.6f'])
fig,ax=plt.subplots(1,2,figsize=(9,3.4))
for a,key,title in [(ax[0],'accuracy','Accuracy'),(ax[1],'loss','Cross-entropy loss')]:
    for s in ['train','val']: a.plot(range(1,21),[r[s+'_'+key] for r in history],label=s)
    a.set(xlabel='Epoch',title=title); a.legend(); a.grid(alpha=.2)
fig.tight_layout(); fig.savefig(OUT/'learning_curves.png',dpi=180); plt.close(fig)
fig,ax=plt.subplots(figsize=(5.6,4.8)); im=ax.imshow(cm,cmap='Blues'); ax.set(xticks=range(10),yticks=range(10),xlabel='Predicted digit',ylabel='True digit',title='Held-out test confusion matrix')
for i in range(10):
    for j in range(10): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=9)
fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(OUT/'confusion_matrix.png',dpi=180); plt.close(fig)
wrong=np.flatnonzero(pred!=y[test]); chosen=list(np.arange(8))+[int(i) for i in wrong if i>=8][:4]; chosen=chosen[:12]; fig,axes=plt.subplots(3,4,figsize=(8,6))
for a in axes.flat: a.axis('off')
for a,i in zip(axes.flat,chosen):
    a.imshow(X[test[i],0],cmap='gray',vmin=0,vmax=1); a.set_title(f'True {y[test[i]]} | Pred {pred[i]}\n{p[i,pred[i]]:.1%}',fontsize=9,color='black' if pred[i]==y[test[i]] else 'firebrick')
fig.tight_layout(); fig.savefig(OUT/'predictions.png',dpi=180); plt.close(fig)
print('Test accuracy:',ta,'Correct:',metrics['correct'],'Best epoch:',best_epoch,'Test loss:',tl)
