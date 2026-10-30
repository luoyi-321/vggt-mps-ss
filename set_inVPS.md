## go to workspace frist
cd /workspace/
## git clone 
git clone https://github.com/luoyi-321/vggt-mps-ss.git
---

## direct to workspace 
cd vggt-mps-ss

## copy dataset to workspace 
scp -P 11645 -r /Users/sulixay/thridPerson_file/suvan/vggt-mps/co3d-main.zip root@157.157.221.29:/workspace/

## install conda 
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

bash Miniconda3-latest-Linux-x86_64.sh

**press enter**

If no
	eval "$(/root/miniconda3/bin/conda shell.bash hook)"
else
    source ~/.bashrc

## create conda env 
conda create -n vggt-mps python==3.10

conda activate vggt-mps

## install requeiment with make 
pip install uv

make install 
vggt download 

unzip  ../co3d-main.zip -d ./

If unzip not found use python instead 
python -m zipfile -e ../co3d-main.zip ./

cd co3d-main

## With check PyTorch version 
pip uninstall torch torchvision torchaudio -y

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

## dowload dataset
pip install requests 

python ./co3d/download_dataset.py \
    --download_folder . \
    --n_download_workers 8 \
    --n_extract_workers 4 \
    --download_categories hotdog,tv,skateboard