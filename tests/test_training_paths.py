import json
import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from ruamel.yaml import YAML

import binary_pretrain
import finetune
from engine_pretrain import train_one_epoch
from modeling import crisis_vit
from modeling.mae.models_vit import VisionTransformer
from models_mae import MaskedAutoencoderViT
from util import dataset
from util.misc import NativeScalerWithGradNormCount


def tiny_vit(**kwargs):
    return VisionTransformer(patch_size=8, embed_dim=16, depth=1, num_heads=2,
                             norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), **kwargs)


class TrainingPaths(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.device = torch.device('cpu')
        self.config = YAML(typ='safe').load(Path(__file__).resolve().parents[1] / 'configs/downstream.yaml')
        self.config.update(image_root=str(self.root), image_res=16, hidden_size=16,
                           batch_size_train=2, batch_size_test=2)
        self.config['schedular'].update(epochs=1)
        self.args = SimpleNamespace(device='cpu', distributed=False, checkpoint='', resume=False,
                                    evaluate=False, seed=0, task=None, visual_encoder='MAE',
                                    visual_encoder_weight=None, output_dir=str(self.root), wandb_enable=False)
        constructor = patch.object(crisis_vit.models_vit, 'vit_base_patch16', tiny_vit)
        constructor.start()
        self.addCleanup(constructor.stop)
        for i in range(3):
            Image.new('RGB', (16, 16), (40 * i, 30, 70)).save(self.root / f'{i}.png')
        for filename, sep in [('split.tsv', '\t'), ('split.csv', ',')]:
            rows = ['image_path' + sep + 'class_label_num'] + [f'{i}.png{sep}{i % 2}' for i in range(3)]
            (self.root / filename).write_text('\n'.join(rows) + '\n')
        for name in ('disaster_types', 'informativeness', 'humanitarian', 'damage_severity'):
            self.config[name] = {key: str(self.root / file) for key, file in
                                 [('train_file', 'split.tsv'), ('val_file', 'split.csv'), ('test_file', 'split.tsv')]}

    def test_downstream_checkpoints_evaluation_and_resume(self):
        encoder = tiny_vit(img_size=16, global_pool=True)
        src = self.root / 'pretrained.pth'
        torch.save({'model': {'img_encoder.' + k: v for k, v in encoder.state_dict().items()}}, src)
        self.args.checkpoint = str(src)

        def local_loaders(datasets, samplers, batch_size, num_workers, is_trains, collate_fns):
            return dataset.create_loader(datasets, samplers, batch_size, [0]*len(datasets), is_trains, collate_fns)

        with patch.object(finetune, 'create_loader', local_loaders):
            finetune.main(self.args, self.config)
            for task in ('dt', 'info', 'human', 'damage'):
                checkpoint = torch.load(self.root / f'checkpoint_best_{task}.pth', map_location='cpu')
                self.assertEqual(checkpoint['task'], task)
            self.args.checkpoint = str(self.root / 'checkpoint_best_info.pth')
            self.args.evaluate = True
            self.config['informativeness']['train_file'] = 'training-file-must-not-be-read'
            with patch.object(finetune, 'train_one_epoch', side_effect=AssertionError('unexpected training')):
                finetune.main(self.args, self.config)
            metrics = json.loads((self.root / 'log.txt').read_text().splitlines()[-1])
            self.assertEqual(metrics['task'], 'info')
            self.assertIn('test_acc', metrics)
            self.assertNotIn('train_loss', metrics)
            self.args.evaluate = False
            self.args.resume = True
            checkpoint = torch.load(self.args.checkpoint, map_location='cpu')
            model, _, opt, _, epoch = finetune.inilise_model(self.args, self.config, self.device, checkpoint, 'info')
            self.assertEqual(epoch, 1)
            self.assertTrue(opt.state_dict()['state'])
            self.assertTrue(torch.equal(model.cls_head_info.weight, checkpoint['model']['cls_head_info.weight']))

            self.assertEqual(next(iter(dict(model.named_parameters()))), 'cls_head_dt.weight')
            for parameter, slots in opt.state.items():
                self.assertEqual(slots['exp_avg'].shape, parameter.shape)
            loss = model(torch.rand(2, 3, 16, 16), torch.tensor([0, 1]), task='info')
            loss.backward()
            opt.step()
            damaged_state = dict(checkpoint['model'])
            del damaged_state['visual_encoder.cls_token']
            with self.assertRaisesRegex(RuntimeError, 'cls_token'):
                finetune.inilise_model(self.args, self.config, self.device,
                                       {**checkpoint, 'model': damaged_state}, 'info')

    def test_binary_head_and_unpadded_evaluation_shards(self):
        model = crisis_vit.CrisisVitPretrainBinary('MAE', self.config, encoder_weights=None)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        head = model.cls_head.weight
        model.create_binary_cls_head()
        self.assertIs(model.cls_head.weight, head)
        original = head.detach().clone()
        loss = model(torch.rand(2, 3, 16, 16), torch.tensor([0, 1]))
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(original, head))
        self.assertEqual(binary_pretrain.checkpoint_task({}, 'checkpoint_last_places_4.pth'), ('places', 4))
        for count in (1, 5):
            samples = [dataset.create_sampler([range(count)], [False], 2, rank)[0] for rank in range(2)]
            self.assertEqual(sorted(i for shard in samples for i in shard), list(range(count)))

    def test_mae_accumulation_keeps_last_microbatch(self):
        model = MaskedAutoencoderViT(img_size=16, patch_size=8, embed_dim=16, depth=1, num_heads=2,
                                     decoder_embed_dim=16, decoder_depth=1, decoder_num_heads=2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scaler = NativeScalerWithGradNormCount()
        args = SimpleNamespace(accum_iter=2, mask_ratio=0.5, warmup_epochs=0, lr=0.01, min_lr=0., epochs=1)
        data = [(torch.rand(2, 3, 16, 16), None) for _ in range(3)]
        with patch.object(optimizer, 'step', wraps=optimizer.step) as step:
            metrics = train_one_epoch(model, data, optimizer, self.device, 0, scaler, args=args)
            self.assertEqual(step.call_count, 2)
            self.assertTrue(torch.isfinite(torch.tensor(metrics['loss'])))


if __name__ == '__main__':
    unittest.main()
