import torch
import torch.nn as nn
import torchvision



class VAE(nn.Module):
    def __init__(self,input_channels:int,latent_dim:int):
        super().__init__()
        self.inp_ch = input_channels
        self.lat_dim = latent_dim

        ## encoder
        modules = []
        self.hidden_dims = [32,64,128,256,512]
        for hid in hidden_dims:
            modules.append(nn.Sequential(
                            nn.Conv2d(self.inp_ch,hid,kernel_size=3,stride=2,padding=1),
                            ## what is below
                            nn.BatchNorm2d(hid),
                            nn.LeakyReLU() ## why this and why not pooling 
            ))
            self.inp_ch = hid
        self.encoder = nn.Sequential(*modules)
        self.fc_mu = nn.Linear(hidden_dims[-1]*4, latent_dim)
        self.fc_var = nn.Linear(hidden_dims[-1]*4, latent_dim)

        ## decoder

        modules=[]

        self.hidden_dims.reverse()
        hid = hidden_dims.shallow_copy()

        for i in range (len(hidden_dims)-1):
            modules.append(nn.Sequential(
                            ## what is output padding
                            nn.ConvTranspose2d(hid[i],hid[i+1],kernel_size=3,stride=2,padding=1,output_padding=1),
                            ## what is below
                            nn.BatchNorm2d(hi),
                            nn.LeakyReLU() ## why this and why not pooling 
            ))
        
        self.decoder = nn.Sequential(*modules)



    def encode(self,input):
        x = self.encoder(input)
        # NCHW
        x = x.flatten(start_dim=1)
        mean    = fc_mu(x) 
        log_var = fc_var(x)
        return mean,log_var

    
    def decode(self,latent_code:Tensor):
        ## change flatten into feature map to fo upconv2d
        x = nn.Linear(self.lat_dim,self.hidden_dims[0]*4)
        print("Decoder's Input shape ",x.shape)
        x = x.view(-1, 512, 2, 2)
        result = self.decoder(x)
        print("Decoder's output  shape before final layer ",result.shape)

        return 

        return 


    ## have to look
    def reparamitirize(self,input:tuple):
        u ,log_var = input
        #why this 0.5 to make it +ve can't we do square or abs value
        std = torch.exp(0.5,log_var)
        e = torch.randn_like(u)
        ## why this
        return u + std*e



    ## given a sample image it will return a reconstructed image
    def forward(self,input:Tensor):
         print("Encoder's Input shape ",input.shape)
         x = self.encode(input)
         print("Encoding shape ",x[0].shape)
         y = self.reparamitirize(x)
         print("latent shape ",y.shape)
         return self.decode(z), x


# if __name__=="__main__":
#     inp  = torch.rand((3,3))
#     print(inp.dtype)
#     vanill_vae = VAE()
#     print(vanilla_vae(inp))
