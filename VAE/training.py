import os
import cv2
from torch.utils.data import Dataloader
from 'dataset' import CelebDataset
from 'model' import VAE


##TODO make a function for shuffling
## load the dataset
images=[]
folder_path = '/Users/rd/Documents/CV/VAE/celeba/img_align_celeba'
if os.path.exists(folder_path):
    print("True")
for idx , image in enumerate(os.listdir(folder_path)):
    img_path = os.path.join(folder_path,image)
    img = cv2.imread(img_path)
    images.append(img)
    if(idx==100):
        break

img_train = images[:80]
img_val  = images[80:]

train_dataset = CelebDataset(img_train)
val_dataset  =  CelebDataset(img_val) 

train_loader =  Dataloader(train_dataset)
val_loader   =  Dataloader(val_dataset)

model_config = {
    "input_channels":3,
    "latent_dim":32
}

model = VAE(**model_config)

for idx , batch in enumerate(train_loader):
    logtis = model(batch)
    loss  = model.loss(batch, logits,)
    model.zero_grad()
    loss.backward()
    




print("Total size ",len(images))


# if __name__=="__main__":

