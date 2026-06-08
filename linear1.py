import torch 
from torch import nn 
from torch import optim 


x=torch.randint(1,100,[80,1],dtype=torch.float32)
y=2*x-4




model=nn.Sequential(
    nn.Linear(1,1)
)

loss_fn=nn.MSELoss()

optimizer=optim.SGD(model.parameters(),lr=0.01)

for i in range(10):
    yp=model(x)
    loss=loss_fn(yp,y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    print(loss.item())
    
    
    
print(model[0].weight.item(),model[0].bias.item())

print(model(x))