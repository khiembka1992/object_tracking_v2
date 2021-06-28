### FACE RECOGNITION SYSTEM

File ./configs/sdk_config.yaml #select cuda, cpu...
File ./configs/cam_infos.yaml #set camera infos

Run application

```python
python main.py
```
# Fastest with cpu
```python
python main_openvino.py
```

# Install jtop
sudo -H pip3 install -U jetson-stats

# Create virtualenv
mkvirtualenv object_tracking_v2 -p python3 --system-site-packages

# Install torch
pip3 install numpy==1.19.4
wget https://nvidia.box.com/shared/static/p57jwntv436lfrd78inwl7iml6p13fzh.whl -O torch-1.8.0-cp36-cp36m-linux_aarch64.whl
pip install torch-1.8.0-cp36-cp36m-linux_aarch64.whl 
sudo apt-get install libjpeg-dev zlib1g-dev libpython3-dev libavcodec-dev libavformat-dev libswscale-dev
git clone --branch v0.9.0 https://github.com/pytorch/vision torchvision
cd torchvision/
export BUILD_VERSION=0.9.0
python3 setup.py install --user

# Install scikit

$ sudo apt-get install liblapack-dev gfortran
$ sudo apt-get install python3-pip
$ sudo pip3 install -U pip
$ sudo pip3 install Cython numpy

2. Scipy

$ wget https://github.com/scipy/scipy/releases/download/v1.3.3/scipy-1.3.3.tar.gz
$ tar -xzvf scipy-1.3.3.tar.gz scipy-1.3.3
$ cd scipy-1.3.3/
$ python3 setup.py install --user

3. Tiff

$ wget https://download.osgeo.org/libtiff/tiff-4.1.0.tar.gz
$ tar -xzvf tiff-4.1.0.tar.gz
$ cd tiff-4.1.0/
$ ./configure
$ make
$ sudo make install

4. Scikit-image

$ sudo apt-get install python3-sklearn
$ sudo apt-get install libaec-dev libblosc-dev libffi-dev libbrotli-dev libboost-all-dev libbz2-dev
$ sudo apt-get install libgif-dev libopenjp2-7-dev liblcms2-dev libjpeg-dev libjxr-dev liblz4-dev liblzma-dev libpng-dev libsnappy-dev libwebp-dev libzopfli-dev libzstd-dev

$ sudo pip3 install imagecodecs
$ sudo pip3 install scikit-image

# Install faiss
sudo apt-get install libatlas-base-dev libatlas3-base
sudo apt-get install clang-8
sudo apt-get install swig
wget https://github.com/Kitware/CMake/releases/download/v3.19.3/cmake-3.19.3.tar.gz
tar xvzf cmake-3.19.3.tar.gz
cd cmake-3.19.3
./configure --prefix=~/cmake &&  make -j

git clone https://github.com/facebookresearch/faiss.git
cd faiss
cmake  -B build -DCMAKE_CXX_COMPILER=clang++-8 -DFAISS_ENABLE_GPU=OFF  -DPython_EXECUTABLE=$(which python3) -DFAISS_OPT_LEVEL=generic -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON

cd build/faiss/python
python setup.py build
sudo python setup.py install

# Other
sudo apt install libcanberra-gtk-module libcanberra-gtk3-module
pip install opencv-contrib-python