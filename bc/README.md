
docker环境在53
docker run -itd --shm-size 40G --gpus all --name rvt2 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility -e NVIDIA_VISIBLE_DEVICES=all -v /data1/dsl/:/workplace peract_new_image:tag bash

环境 cuda-11.3
conda env create -f /workplace/BC-main/bc/environmentfinal.yml
失败的话继续
pip install --no-deps -r /workplace/BC-main/bc/requirements.txt
安装
libero 
cd /workplace/BC-main/LIBERO-master
pip install -e.

安装
metaworld             
cd /workplace/BC-main/Metaworld
pip install -e.

第一个工作训练
python train.py agent=bcrgbdcam suite=liberorgbdcam dataloader=liberorgbdcam suite/task=libero_10 suite.hidden_dim=256 suite.history=false suite.frame_stack=1 suite.eval_every_steps=25000 eval=true

第一个工作验证
/opt/conda/envs/bc/lib/python3.9/site-packages/robosuite/utils/binding_utils.py 这里有点小bug，可能需要改下，参考/workplace/BC-main/binding_utils.py

python eval_raytest.py agent=bcrgbdcam suite=liberorgbdcam dataloader=liberorgbdcam suite/task=libero_10 suite.hidden_dim=256 suite.history=false suite.frame_stack=1

第一个工作生成数据集
/workplace/BC-main/bc/data_generation/liberodepthcam.py

第二个工作环境
conda env create -f /workplace/BC-main/bc/environmentfinal2.yml
pip install --no-deps -r /workplace/BC-main/bc/requirements2.txt

可能需要单独装一下
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118

安装
libero 
cd /workplace/BC-main/LIBERO-master
pip install -e.

安装
metaworld             
cd /workplace/BC-main/Metaworld
pip install -e.


安装
/workplace/BC-main/Pointnet2_PyTorch-master/pointnet2_ops_lib

训练命令
python train.py agent=bcrgbdcamknngtwopegpwgclipvggtspatial suite=liberovggt dataloader=liberorgbdcamcliptopkvggtspatial suite/task=libero_10 suite.hidden_dim=256 suite.history=false suite.frame_stack=1 with_feature_3d=false

验证命令



生成数据的代码
/workplace/BC-main/bc/data_generation/datavggtb.py

