"""Synthetic H36M-format integration test; these errors are NOT research results."""
import argparse
import os
import pickle
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from lib.utils.tools import get_config
from lib.data.datareader_h36m import DataReaderH36M
from train import train_with_config, set_random_seed


def main():
    torch.set_num_threads(2)
    set_random_seed(0)
    args = get_config(str(ROOT/'configs/pose3d/SAMA-author-h36m.yaml'))
    args.epochs, args.batch_size = 1, 1
    # Real 243-frame model and real preprocessing/trainer; only poses are synthetic.
    rng = np.random.default_rng(12)
    with tempfile.TemporaryDirectory(prefix='sama-training-') as directory:
        previous = Path.cwd()
        try:
            os.chdir(directory)
            raw = Path('data/motion3d')
            raw.mkdir(parents=True)
            data = {}
            for split in ('train', 'test'):
                pose = rng.normal(size=(243,17,3)).astype(np.float32)*100
                pose[...,:2] += 500
                data[split] = dict(joint_2d=pose[...,:2].copy(), joint3d_image=pose,
                    confidence=np.ones((243,17),dtype=np.float32),
                    camera_name=np.array(['55011271']*243), source=np.array(['synthetic_camera']*243),
                    action=np.array(['Synthetic']*243), **{'2.5d_factor':np.ones(243), 'joints_2.5d_image':pose.copy()})
            with open(raw/args.dt_file,'wb') as f:
                pickle.dump(data,f)
            reader = DataReaderH36M(243,1,81,243,dt_root=str(raw),dt_file=args.dt_file)
            tx,vx,ty,vy = reader.get_sliced_data()
            for split,x,y in [('train',tx,ty),('test',vx,vy)]:
                path = Path(args.data_root)/'H36M-SH'/split
                path.mkdir(parents=True)
                for i,(inp,out) in enumerate(zip(x,y)):
                    with open(path/f'{i:08d}.pkl','wb') as f:
                        pickle.dump(dict(data_input=inp,data_label=out),f)
            opts = argparse.Namespace(checkpoint='checkpoint/test', pretrained='', selection='',
                                      resume='', evaluate='', num_workers=0, seed=0)
            train_with_config(args,opts)
            checkpoint = torch.load('checkpoint/test/latest_epoch.bin',map_location='cpu',weights_only=False)
            assert checkpoint['epoch']==1 and np.isfinite(checkpoint['min_loss'])
            assert Path('checkpoint/test/best_epoch.bin').is_file()
            # Verify the actual resume branch and optimizer restoration, then evaluation-only CLI path.
            args.epochs = 2
            opts.resume = 'checkpoint/test/latest_epoch.bin'
            train_with_config(args,opts)
            checkpoint = torch.load(opts.resume,map_location='cpu',weights_only=False)
            assert checkpoint['epoch']==2
            opts.resume = ''
            opts.evaluate = 'checkpoint/test/best_epoch.bin'
            train_with_config(args,opts)
            print('PASS: 243-frame preprocessing, train/eval, best/latest save, resume, evaluation-only (synthetic data)')
        finally:
            os.chdir(previous)


if __name__ == '__main__':
    main()
