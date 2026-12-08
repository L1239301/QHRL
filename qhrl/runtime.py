"""Register the two author layers in Ultralytics 8.4.37 without editing its installation."""
import inspect
import os
from pathlib import Path


def register_lrdi():
    os.environ.setdefault('YOLO_CONFIG_DIR', str(Path(__file__).resolve().parents[1]/'outputs/settings'))
    import ultralytics
    if ultralytics.__version__ != '8.4.37':
        raise RuntimeError('This release is pinned to ultralytics==8.4.37.')
    from ultralytics.nn import tasks, modules
    from ultralytics.nn.modules import conv
    from qhrl.lrdi import WBFPNP3, WBFPNP4
    for name, cls in [('WBFPNP3',WBFPNP3),('WBFPNP4',WBFPNP4)]:
        setattr(conv,name,cls)
        setattr(modules,name,cls)
        setattr(tasks,name,cls)
    if getattr(tasks.parse_model,'_qhrl_registered',False):
        return
    source=inspect.getsource(tasks.parse_model)
    marker='        elif m is Concat:'
    if source.count(marker)!=1:
        raise RuntimeError('Unexpected model parser. Install the pinned upstream version.')
    branch=('        elif m in (WBFPNP3, WBFPNP4):\n'
            '            input_channels = [ch[x] for x in f]\n'
            '            args = [input_channels, *args]\n'
            '            c2 = input_channels[0] if m is WBFPNP3 else input_channels[1]\n')
    namespace=dict(vars(tasks))
    exec(compile(source.replace(marker,branch+marker),'<qhrl_model_parser>','exec'),namespace)
    tasks.parse_model=namespace['parse_model']
    tasks.parse_model._qhrl_registered=True


def configure(seed=42):
    from qhrl.environment import clear_experiment_env
    clear_experiment_env()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':16:8')
    os.environ.setdefault('WANDB_MODE','disabled')
    register_lrdi()
    import torch
    import numpy as np
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

