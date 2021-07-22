### FACE RECOGNITION SYSTEM

File ./configs/sdk_config.yaml #select cuda, cpu...<br/>
File ./configs/cam_infos.yaml #set camera infos<br/>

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
pip3 install numpy==1.19.4<br/>
wget https://nvidia.box.com/shared/static/p57jwntv436lfrd78inwl7iml6p13fzh.whl -O torch-1.8.0-cp36-cp36m-linux_aarch64.whl<br/>
pip install torch-1.8.0-cp36-cp36m-linux_aarch64.whl<br/>
sudo apt-get install libjpeg-dev zlib1g-dev libpython3-dev libavcodec-dev libavformat-dev libswscale-dev<br/>
git clone --branch v0.9.0 https://github.com/pytorch/vision torchvision<br/>
cd torchvision/<br/>
export BUILD_VERSION=0.9.0<br/>
python3 setup.py install --user<br/>

# Install scikit

$ sudo apt-get install liblapack-dev gfortran<br/>
$ sudo apt-get install python3-pip<br/>
$ sudo pip3 install -U pip<br/>
$ sudo pip3 install Cython numpy<br/>

2. Scipy

$ wget https://github.com/scipy/scipy/releases/download/v1.3.3/scipy-1.3.3.tar.gz<br/>
$ tar -xzvf scipy-1.3.3.tar.gz scipy-1.3.3<br/>
$ cd scipy-1.3.3/<br/>
$ python3 setup.py install --user<br/>

3. Tiff

$ wget https://download.osgeo.org/libtiff/tiff-4.1.0.tar.gz<br/>
$ tar -xzvf tiff-4.1.0.tar.gz<br/>
$ cd tiff-4.1.0/<br/>
$ ./configure<br/>
$ make<br/>
$ sudo make install<br/>

4. Scikit-image

$ sudo apt-get install python3-sklearn<br/>
$ sudo apt-get install libaec-dev libblosc-dev libffi-dev libbrotli-dev libboost-all-dev libbz2-dev<br/>
$ sudo apt-get install libgif-dev libopenjp2-7-dev liblcms2-dev libjpeg-dev libjxr-dev liblz4-dev liblzma-dev libpng-dev libsnappy-dev libwebp-dev libzopfli-dev libzstd-dev<br/>

$ sudo pip3 install imagecodecs<br/>
$ sudo pip3 install scikit-image<br/>

# Install faiss
sudo apt-get install libatlas-base-dev libatlas3-base<br/>
sudo apt-get install clang-8<br/>
sudo apt-get install swig<br/>
wget https://github.com/Kitware/CMake/releases/download/v3.19.3/cmake-3.19.3.tar.gz<br/>
tar xvzf cmake-3.19.3.tar.gz<br/>
cd cmake-3.19.3<br/>
./configure --prefix=~/cmake &&  make -j<br/>
cd ~
alias cmake=~/cmake-3.19.3/bin/cmake
git clone https://github.com/facebookresearch/faiss.git<br/>
cd faiss<br/>
cmake  -B build -DCMAKE_CXX_COMPILER=clang++-8 -DFAISS_ENABLE_GPU=OFF  -DPython_EXECUTABLE=$(which python3) -DFAISS_OPT_LEVEL=generic -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON<br/>
make -j2
cd build/faiss/python<br/>
python setup.py build<br/>
sudo python3 setup.py install<br/>

# Other
sudo apt install libcanberra-gtk-module libcanberra-gtk3-module<br/>
pip install opencv-contrib-python<br/>
# Install lib
```
pip install gTTS pydub  #Text to speech and play sound
```
