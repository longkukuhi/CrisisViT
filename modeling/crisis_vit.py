
from modeling.mae import models_vit
from torch import nn
import torch.nn.functional as F
import torch
from timm.models.layers import create_classifier
import timm

from util.pos_embed import interpolate_pos_embed


def load_encoder_weights(encoder, state):
    """Load a bare MAE/ViT or an encoder from a CrisisViT training checkpoint."""
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    for prefix in ('visual_encoder.', 'img_encoder.', 'mae_model.'):
        if any(key.startswith(prefix) for key in state):
            state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
            break
    if hasattr(encoder, 'pos_embed'):
        interpolate_pos_embed(encoder, state)
    expected = encoder.state_dict()
    backbone = [key for key in expected if key.startswith(('patch_embed.', 'blocks.', 'conv1.', 'layer'))]
    missing = [key for key in backbone if key not in state and not key.endswith('num_batches_tracked')]
    if not backbone or missing:
        raise ValueError(f'Checkpoint does not contain the expected encoder weights: {missing[:3]}')
    for key in ('head.weight', 'head.bias', 'fc.weight', 'fc.bias'):
        if key in state and (key not in expected or state[key].shape != expected[key].shape):
            del state[key]
    return encoder.load_state_dict(state, strict=False)


def prepare_mae_model(model_name='vit_base_patch16', chkpt_dir='mae_finetuned_vit_base.pth',
                      image_res=224, drop_path_rate=0.1, global_pool=True):
    model = models_vit.__dict__[model_name](img_size=image_res, drop_path_rate=drop_path_rate,
                                            global_pool=global_pool)
    if chkpt_dir:
        checkpoint = torch.load(chkpt_dir, map_location='cpu')
        print(load_encoder_weights(model, checkpoint.get('model', checkpoint)))
    return model


def prepare_vit_model(image_res, pretrained=True):

    if image_res == 224:
        if not timm.is_model('vit_base_patch16_224_in21k'):
            raise ValueError('The 224px ImageNet-21k ViT encoder requires a timm build '
                             'that registers vit_base_patch16_224_in21k, such as timm 0.4.12')
        model = timm.create_model('vit_base_patch16_224_in21k', pretrained=pretrained)
        print("The resolution of image is 224")
    elif image_res == 384:
        model = timm.create_model('vit_base_patch16_384', pretrained=pretrained)
        print("The resolution of image is 384")
    else:
        raise ValueError(f'Unsupported ViT resolution: {image_res}')
    return model


class CrisisCNN(nn.Module):
    def __init__(self, model_name, config, task='incidence', pretrained=True):
        super(CrisisCNN, self).__init__()

        self.image_res = config['image_res']
        self.task = task

        self.img_encoder = self.prepare_img_encoder(model_name, config, pretrained)

        self.sigmoid = nn.Sigmoid()

    def prepare_img_encoder(self, model_name, config, pretrained=True):
        if model_name == 'resnet34':
            if self.task == 'incidence':
                self.img_encoder = timm.create_model('resnet34', pretrained=pretrained, num_classes=43)
                self.global_pool_inci, self.fc_inci = create_classifier(512, 43,
                                                                        pool_type='avg')

            elif self.task == 'place':
                self.img_encoder = timm.create_model('resnet34', pretrained=pretrained, num_classes=49)
                self.global_pool_plac, self.fc_plac = create_classifier(512, 49,
                                                                        pool_type='avg')

            elif self.task == 'multi':
                self.img_encoder = timm.create_model('resnet34', pretrained=pretrained, num_classes=1)

                self.global_pool_inci, self.fc_inci = create_classifier(512, 43,
                                                              pool_type='avg')
                self.global_pool_plac, self.fc_plac = create_classifier(512, 49,
                                                              pool_type='avg')
                # self.cls_head_inci = nn.Linear(512*49, 43)
                # self.cls_head_plac = nn.Linear(512*49, 49)

        elif model_name == 'resnet101d':
            if self.task == 'incidence':
                self.img_encoder = timm.create_model('resnet101d', pretrained=pretrained, num_classes=43)
                self.global_pool_inci, self.fc_inci = create_classifier(512*4, 43,
                                                                        pool_type='avg')

            elif self.task == 'place':
                self.img_encoder = timm.create_model('resnet101d', pretrained=pretrained, num_classes=49)
                self.global_pool_plac, self.fc_plac = create_classifier(512*4, 49,
                                                                        pool_type='avg')

            elif self.task == 'multi':
                self.img_encoder = timm.create_model('resnet101d', pretrained=pretrained, num_classes=1)
                self.global_pool_inci, self.fc_inci = create_classifier(512*4, 43,
                                                                        pool_type='avg')
                self.global_pool_plac, self.fc_plac = create_classifier(512*4, 49,
                                                                        pool_type='avg')


        return self.img_encoder

    def forward(self, image, labels_inci=None, labels_plac=None, task='incidence', train=True):
        # image: (batch_size, 3, image_res, image_res)
        if task == 'multi':
            out = self.img_encoder.forward_features(image)
            out_inci = self.global_pool_inci(out)
            # out = out.flatten(1)
            out_inci = self.fc_inci(out_inci)

            out_plac = self.global_pool_plac(out)
            out_plac = self.fc_plac(out_plac)

            # out_inci = self.cls_head_inci(out)
            # out_plac = self.cls_head_plac(out)

            if train:
                loss_incidents = F.cross_entropy(out_inci, labels_inci)
                loss_places = F.cross_entropy(out_plac, labels_plac)
                return loss_incidents, loss_places
            else:
                return out_inci, out_plac

        else:
            if task == 'incidence':
                out = self.img_encoder.forward_features(image)
                # out_inci = self.cls_head_inci(out)
                out_inci = self.global_pool_inci(out)
                out_inci = self.fc_inci(out_inci)

                if train:
                    loss = F.cross_entropy(out_inci, labels_inci)
                    return loss
                else:
                    # out = self.sigmoid(out)
                    return out_inci

            elif task == 'place':
                out = self.img_encoder.forward_features(image)
                # out_plac = self.cls_head_plac(out)
                out_plac = self.global_pool_plac(out)
                out_plac = self.fc_plac(out_plac)
                if train:
                    loss = F.cross_entropy(out_plac, labels_plac)
                    return loss
                else:
                    return out_plac
            else:
                raise ValueError('task should be incidence or place.')


class CrisisVit(nn.Module):
    def __init__(self, model_name, config, encoder_weights='mae_finetuned_vit_base.pth'):
        super(CrisisVit, self).__init__()

        self.image_res = config['image_res']

        self.img_encoder = self.prepare_img_encoder(model_name, config, encoder_weights)

        self.cls_head_inci = nn.Sequential(
            nn.Linear(self.img_encoder.num_features, config['hidden_size']),
            nn.ReLU(),
            nn.Linear(config['hidden_size'], 43)
        )

        self.cls_head_plac = nn.Sequential(
            nn.Linear(self.img_encoder.num_features, config['hidden_size']),
            nn.ReLU(),
            nn.Linear(config['hidden_size'], 49)
        )

        self.sigmoid = nn.Sigmoid()

    def prepare_img_encoder(self, model_name, config, encoder_weights='mae_finetuned_vit_base.pth'):
        if model_name == 'ViT':
            self.img_encoder = prepare_vit_model(self.image_res, pretrained=bool(encoder_weights))
        elif model_name == 'MAE':
            self.img_encoder = prepare_mae_model(chkpt_dir=encoder_weights, image_res=self.image_res)
        return self.img_encoder

    def forward(self, image, labels_inci=None, labels_plac=None, task='incidence', train=True):
        # image: (batch_size, 3, image_res, image_res)
        if task == 'multi':
            out = self.img_encoder.forward_features(image)
            preds_inci = self.cls_head_inci(out)
            preds_plac = self.cls_head_plac(out)
            if train:
                loss_incidents = F.cross_entropy(preds_inci, labels_inci)
                loss_places = F.cross_entropy(preds_plac, labels_plac)
                return loss_incidents, loss_places
            else:
                return preds_inci, preds_plac

        elif task == 'incidence':
            out = self.img_encoder.forward_features(image)
            preds_inci = self.cls_head_inci(out)
            if train:
                loss_incidents = F.cross_entropy(preds_inci, labels_inci)
                return loss_incidents
            else:
                return preds_inci

        elif task == 'place':
            # out = self.mae_model.forward_features(image)
            out = self.img_encoder.forward_features(image)
            preds_plac = self.cls_head_plac(out)
            if train:
                loss_places = F.cross_entropy(preds_plac, labels_plac)
                return loss_places
            else:
                return preds_plac

        else:
            raise NotImplementedError

    def get_mae_model(self):
        return self.img_encoder

    def get_vit_model(self):
        return self.img_encoder

class CrisisVitPretrainBinary(nn.Module):
    def __init__(self, model_name, config, encoder_weights='mae_finetuned_vit_base.pth'):
        super().__init__()
        self.visual_encoder = build_visual_encoder(model_name, config, encoder_weights)
        self.cls_head = nn.Linear(self.visual_encoder.num_features, 2)
        self.create_binary_cls_head()

    def forward(self, image, labels, train=True):
        features = self.visual_encoder.forward_features(image)
        if features.ndim == 4:
            features = self.visual_encoder.global_pool(features)
        preds = self.cls_head(features)
        return F.cross_entropy(preds, labels) if train else preds

    def create_binary_cls_head(self):
        # Keep the parameters registered with both DDP and the optimizer.
        nn.init.normal_(self.cls_head.weight, std=0.02)
        nn.init.zeros_(self.cls_head.bias)


def build_visual_encoder(name, config, encoder_weights):
    if name == 'MAE':
        return prepare_mae_model(chkpt_dir=encoder_weights, image_res=config['image_res'],
                                 drop_path_rate=config['mae']['drop_path'],
                                 global_pool=config['mae']['global_pool'])
    if name == 'ViT':
        return prepare_vit_model(config['image_res'], pretrained=bool(encoder_weights))
    if name == 'resnet':
        return timm.create_model('resnet18', pretrained=bool(encoder_weights))
    raise ValueError(f'Unknown encoder: {name}')


class CrisisVitDs(nn.Module):
    def __init__(self, model_name, config, encoder_weights='mae_finetuned_vit_base.pth'):
        super().__init__()
        encoder = build_visual_encoder(model_name, config, encoder_weights)
        width = encoder.num_features
        self.cls_head_dt = nn.Linear(width, 7)
        self.cls_head_info = nn.Linear(width, 2)
        self.cls_human = nn.Linear(width, 4)
        self.cls_damage = nn.Linear(width, 3)
        # Historical optimizer checkpoints identify parameters by their registration order.
        self.visual_encoder = encoder
        for head in (self.cls_head_dt, self.cls_head_info, self.cls_human, self.cls_damage):
            nn.init.normal_(head.weight, std=0.02)
            nn.init.zeros_(head.bias)

    def task_head(self, task):
        return {'dt': self.cls_head_dt, 'info': self.cls_head_info,
                'human': self.cls_human, 'damage': self.cls_damage}[task]

    def forward(self, image, labels=None, task='info', train=True):
        features = self.visual_encoder.forward_features(image)
        if features.ndim == 4:
            features = self.visual_encoder.global_pool(features)
        preds = self.task_head(task)(features)
        return F.cross_entropy(preds, labels) if train else preds
