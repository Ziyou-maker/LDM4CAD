# LDM4CAD
Conditional generation of CAD models based on latent diffusion models
## Prerequisites
* Linux
* NVIDIA GPU + CUDA CuDNN
* Python 3.9, PyTorch 1.13.1

Install python package dependencies through pip:
```
pip install -r requirements.txt
```
Install pythonocc (OpenCASCADE) by conda:
```
conda install -c conda-forge pythonocc-core=7.8.1
```
## Data
Download the [DeepCAD dataset](https://github.com/rundiwu/DeepCAD), process it with the [Skexgen](https://github.com/samxuxiang/SkexGen) method, and put the processed segmentation folder in the data folder.
## VAE training
To train the autoencoder:
```
python train.py --exp_name ldm4cad -g 0
```
## Evaluate the results of VAE
After training the autoencoder, run the model to reconstruct all test data:
```
python test.py --exp_name ldm4cad --mode rec --ckpt 1000 -g 0
```
To evaluate the VAE:
```
cd evaluation
python evaluate_ae_acc.py --src ../proj_log/ldm4cad/results/test_1000
python evaluate_ae_cd.py --src ../proj_log/ldm4cad/results/test_1000
```
## LDM training 
encode all data to latent space:
```
python test.py --exp_name ldm4cad --mode enc --ckpt 1000 -g 0
python h52npy.py
```
To train the LDM:
```
python ldmtrain.py --latent_vectors_path ... --save_model_path ...
```
## LDM testing
```
CUDA_VISIBLE_DEVICES=0 python ldminference.py --model_path ... --num_samples ... --save_dir ...
```
## Evaluate the results of LDM
```
cd dataset
python json2pc.py --only_test
```
To evaluate the LDM:
```
python test.py --exp_name ldm4cad --mode dec --ckpt 1000 --z_path ...
cd evaluation
python collect_gen_pc.py --src ...
python evaluate_gen_torch.py --src ... - g 0
```
