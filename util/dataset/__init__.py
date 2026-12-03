import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image

from util.dataset.visual_dataset import contrastive_pretrain_dataset, pretrain_dataset
from util.dataset.visual_dataset import binary_incidentonem
from util.dataset.visual_dataset import crisis_image_benchmarks
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

def create_dataset(dataset, config, evaluate=False):
    # augmentations
    # jinyu: add augmentation
    # todo: add augmentation with augreg
    # construct data loader

    mean = IMAGENET_DEFAULT_MEAN
    std = IMAGENET_DEFAULT_STD
    normalize = transforms.Normalize(mean=mean, std=std)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size=config['image_res'], scale=(0.2, 1.)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        normalize,
    ])


    test_transform = transforms.Compose([
        transforms.Resize((config['image_res'], config['image_res']), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        normalize,
    ])

    image_options = {'image_root': config['image_root']} if 'image_root' in config else {}
    if dataset == 'pretrain':
        return (pretrain_dataset(config['train_file'], train_transform, **image_options),
                pretrain_dataset(config['val_file'], test_transform, **image_options))

    splits = config[dataset]
    evaluation_sets = (crisis_image_benchmarks(splits['val_file'], test_transform, **image_options),
                       crisis_image_benchmarks(splits['test_file'], test_transform, **image_options))
    if evaluate:
        return evaluation_sets
    train_set = crisis_image_benchmarks(splits['train_file'], train_transform, **image_options)
    return (train_set, *evaluation_sets)


def create_binary_dataset(dataset, config, task, evaluate=False):
    # augmentations
    # jinyu: add augmentation
    # todo: add augmentation with augreg
    # construct data loader

    mean = IMAGENET_DEFAULT_MEAN
    std = IMAGENET_DEFAULT_STD
    normalize = transforms.Normalize(mean=mean, std=std)

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(size=config['image_res'], scale=(0.2, 1.)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
        ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        normalize,
    ])


    test_transform = transforms.Compose([
        transforms.Resize((config['image_res'], config['image_res']), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        normalize,
    ])

    image_options = {'image_root': config['image_root']} if 'image_root' in config else {}
    label_key = {'incidents': 'incidents_binary', 'places': 'places_binary'}[dataset]
    val_set = binary_incidentonem(config['incidentonem_val'], test_transform, label_key, task, **image_options)
    if evaluate:
        return (val_set,)
    train_set = binary_incidentonem(config['incidentonem_train'], train_transform, label_key, task, **image_options)
    return train_set, val_set


def vqa_collate_fn(batch):
    image_list, question_list, answer_list, weight_list, n = [], [], [], [], []
    for image, question, answer, weights in batch:
        image_list.append(image)
        question_list.append(question)
        weight_list += weights
        answer_list += answer
        n.append(len(answer))
    return torch.stack(image_list, dim=0), question_list, answer_list, torch.Tensor(weight_list), n


def create_sampler(datasets, shuffles, num_tasks, global_rank):
    samplers = []
    for dataset, shuffle in zip(datasets, shuffles):
        if shuffle:
            sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=num_tasks, rank=global_rank)
        else:
            sampler = range(global_rank, len(dataset), num_tasks)
        samplers.append(sampler)
    return samplers


def create_loader(datasets, samplers, batch_size, num_workers, is_trains, collate_fns):
    loaders = []
    for dataset, sampler, bs, n_worker, is_train, collate_fn in zip(datasets, samplers, batch_size, num_workers,
                                                                    is_trains, collate_fns):
        if is_train:
            shuffle = (sampler is None)
            drop_last = True
        else:
            shuffle = False
            drop_last = False
        loader = DataLoader(
            dataset,
            batch_size=bs,
            num_workers=n_worker,
            pin_memory=True,
            sampler=sampler,
            shuffle=shuffle,
            collate_fn=collate_fn,
            drop_last=drop_last,
        )
        loaders.append(loader)
    return loaders