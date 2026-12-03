import argparse
import os
from ruamel.yaml import YAML
import numpy as np
import random
import time
import datetime
import json
from pathlib import Path
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist


from util import utils
from util.dataset import create_dataset, create_sampler, create_loader
from scheduler import create_scheduler
from optim import create_optimizer

from modeling.crisis_vit import CrisisVitDs, load_encoder_weights


def train_one_epoch(model, data_loader, optimizer, epoch, warmup_steps, device, scheduler, config, args, task):
    # train
    model.train()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=50, fmt='{value:.6f}'))
    metric_logger.add_meter('loss', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    header = 'Train Epoch: [{}]'.format(epoch)
    print_freq = 50
    step_size = 100
    warmup_iterations = warmup_steps * step_size

    if args.distributed:
        data_loader.sampler.set_epoch(epoch)

    for i, (image, labels) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        optimizer.zero_grad()

        image = image.to(device, non_blocking=True)
        # print(incidents_labels)
        labels = labels.to(device, non_blocking=True)

        loss= model(image, labels=labels, task=task)

        loss.backward()
        optimizer.step()

        # if i % 3000 == 0 and args.multi_task:
        #     _, pred_inci_class = preds_inci.max(1)
        #     acc_inci = (incidents_labels == pred_inci_class).sum() / incidents_labels.size(0) * 100
        #     _, pred_plac_class = preds_plac.max(1)
        #     acc_plac = (places_labels == pred_plac_class).sum() / places_labels.size(0) * 100
        #     print(f'Pred_inci_acc: {acc_inci}, Pred_plac_acc: {acc_plac}')


        metric_logger.update(loss=loss.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if epoch == 0 and i % step_size == 0 and i <= warmup_iterations:
            scheduler.step(i // step_size)

            # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger.global_avg())
    return {k: float("{:.4f}".format(meter.global_avg)) for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluation(model, data_loader, device, task):
    model = utils.evaluation_model(model)
    model.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")

    metric_logger.add_meter('acc', utils.SmoothedValue())
    header = 'Evaluation:'
    print_freq = 50

    for images, labels in metric_logger.log_every(data_loader, print_freq, header):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)


        prediction = model(images, labels, task=task, train=False)

        _, pred_class = prediction.max(1)
        accuracy = (labels == pred_class).sum() / labels.size(0) * 100

        metric_logger.meters['acc'].update(accuracy.item(), n=images.size(0))

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger.global_avg())
    return {k: float("{:.4f}".format(meter.global_avg)) for k, meter in metric_logger.meters.items()}



def train_one_task(start_epoch, max_epoch, warmup_steps,
                    model, model_without_ddp,
                    lr_scheduler, optimizer,
                   train_loader, val_loader, test_loader,
                   device, config, args, task, best_val=float('-inf')):

    start_time = time.time()
    best = best_val
    epochs = [start_epoch] if args.evaluate else range(start_epoch, max_epoch)
    for epoch in epochs:
        stats = {'task': task, 'epoch': epoch}
        if not args.evaluate:
            if epoch > 0:
                lr_scheduler.step(epoch + warmup_steps)
            train_stats = train_one_epoch(model, train_loader, optimizer, epoch, warmup_steps,
                                          device, lr_scheduler, config, args, task)
            stats.update({f'train_{k}': v for k, v in train_stats.items()})

        val_stats = evaluation(model, val_loader, device, task)
        stats.update({f'val_{k}': v for k, v in val_stats.items()})
        improved = val_stats['acc'] > best
        if args.evaluate or improved:
            test_stats = evaluation(model, test_loader, device, task)
            stats.update({f'test_{k}': v for k, v in test_stats.items()})
        if not args.evaluate:
            lr_scheduler.step(epoch + warmup_steps + 1)
        if utils.is_main_process():
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as stream:
                stream.write(json.dumps(stats) + "\n")
            if improved and not args.evaluate:
                state = {'model': model_without_ddp.state_dict(), 'optimizer': optimizer.state_dict(),
                         'lr_scheduler': lr_scheduler.state_dict(), 'config': config, 'epoch': epoch,
                         'task': task, 'best_val_acc': val_stats['acc']}
                torch.save(state, os.path.join(args.output_dir, f'checkpoint_best_{task}.pth'))
            if args.wandb_enable:
                import wandb
                wandb.log(stats)
        best = max(best, val_stats['acc'])

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

def inilise_model(args, config, device, checkpoint, task):
    model = CrisisVitDs(args.visual_encoder, config, None if checkpoint is not None else args.visual_encoder_weight)
    model = model.to(device)

    arg_opt = utils.AttrDict(config['optimizer'])
    optimizer = create_optimizer(arg_opt, model)
    arg_sche = utils.AttrDict(config['schedular'])
    lr_scheduler, _ = create_scheduler(arg_sche, optimizer)

    start_epoch = 0

    if checkpoint is not None:
        state = checkpoint.get('model', checkpoint)
        state = {key.removeprefix('module.'): value for key, value in state.items()}
        if args.resume or args.evaluate:
            # Downstream checkpoints must restore the trained encoder, including tokens and norms.
            state = {('visual_encoder.' + key[len('mae_model.'):] if key.startswith('mae_model.') else key): value
                     for key, value in state.items()}
            model.load_state_dict(state, strict=True)
        else:
            print(load_encoder_weights(model.visual_encoder, state))
            heads = {key: value for key, value in state.items()
                     if key.startswith(('cls_head_dt.', 'cls_head_info.', 'cls_human.', 'cls_damage.'))}
            model.load_state_dict(heads, strict=False)
        if args.evaluate:
            start_epoch = checkpoint.get('epoch', 0)
        if args.resume:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            start_epoch = checkpoint['epoch'] + 1

    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        model_without_ddp = model.module

    return model, model_without_ddp, optimizer, lr_scheduler, start_epoch


def main(args, config):
    utils.init_distributed_mode(args)

    device = torch.device(args.device)

    # fix the seed for reproducibility
    if args.seed is not None:
        print("Using seed: ", (int(args.seed) + utils.get_rank()))
        seed = int(args.seed) + utils.get_rank()
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
    else:
        print("Do not use seed")

    cudnn.benchmark = True


    max_epoch = config['schedular']['epochs']
    warmup_steps = config['schedular']['warmup_epochs']


    tasks = {'dt': 'disaster_types', 'info': 'informativeness',
             'human': 'humanitarian', 'damage': 'damage_severity'}
    checkpoint = torch.load(args.checkpoint, map_location='cpu') if args.checkpoint else None
    task = args.task
    if args.resume or args.evaluate:
        if checkpoint is None:
            raise ValueError('Evaluation and resume require --checkpoint with a downstream model')
        saved_task = checkpoint.get('task')
        if task and saved_task and task != saved_task:
            raise ValueError(f'The checkpoint was trained for {saved_task}, requested {task}')
        task = task or saved_task
        if not task:
            raise ValueError('Specify --task for a legacy checkpoint without a saved task name')
    if task:
        tasks = {task: tasks[task]}

    if utils.is_main_process() and args.wandb_enable:
        import wandb
        wandb_config = {
            'lr': config['optimizer']['lr'],
            'epochs': config['schedular']['epochs'],
            'batch_size': config['batch_size_train'],
        }
        wandb.init(project=args.project,
                   tags=["IncidentOneM", args.tag],
                   config=wandb_config, save_code=True  # , mode="offline"
                   )
        wandb.config.update(args)
        wandb.save(os.path.join(args.output_dir, 'config.yaml'))
        wandb.save('main_pretrain.py')
        wandb.save('modeling/crisis_vit.py')


    for task, dataset_name in tasks.items():
        datasets = create_dataset(dataset_name, config, evaluate=args.evaluate)
        stages = [False, False] if args.evaluate else [True, False, False]
        samplers = (create_sampler(datasets, stages, utils.get_world_size(), utils.get_rank())
                    if args.distributed else [None] * len(stages))
        sizes = [config['batch_size_train'] if train else config['batch_size_test'] for train in stages]
        loaders = create_loader(datasets, samplers, sizes, [2] * len(stages), stages, [None] * len(stages))
        if args.evaluate:
            loaders.insert(0, None)
        model, model_without_ddp, optimizer, lr_scheduler, start_epoch = inilise_model(
            args, config, device, checkpoint, task)
        best_val = checkpoint.get('best_val_acc', float('-inf')) if args.resume else float('-inf')
        train_one_task(start_epoch, max_epoch, warmup_steps, model, model_without_ddp,
                       lr_scheduler, optimizer, *loaders, device, config, args, task, best_val)
        del model, model_without_ddp, optimizer, lr_scheduler

    if utils.is_main_process() and args.wandb_enable:
          wandb.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/downstream.yaml')
    parser.add_argument('--checkpoint', default='')
    parser.add_argument('--resume', nargs='?', const=True, default=False, type=utils.parse_bool)
    parser.add_argument('--output_dir', default='output/')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', default=None)
    parser.add_argument('--evaluate', nargs='?', const=True, default=False, type=utils.parse_bool)
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--distributed', nargs='?', const=True, default=True, type=utils.parse_bool)


    # parser.add_argument('--task', default='incidence', type=str)
    parser.add_argument('--task', choices=('dt', 'info', 'human', 'damage'))
    parser.add_argument('--visual_encoder', default='MAE')
    parser.add_argument('--visual_encoder_weight', default='mae_finetuned_vit_base.pth')
    parser.add_argument('--image_res', default=None, type=int, help='The resolution of the image')

    # wandb
    parser.add_argument('--project', type=str, default='IncidentOneM_downstreams',
                         help='project name for wandb')
    parser.add_argument('--wandb_enable', action='store_true',
                        help='enable wandb to record')
    parser.add_argument('--tag', type=str, default='MAE',
                         help='Tag for wandb')
    args = parser.parse_args()

    yaml = YAML(typ='safe')
    with open(args.config) as stream:
        config = yaml.load(stream)
    if args.image_res is not None:
        config['image_res'] = args.image_res

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if int(os.environ.get('RANK', os.environ.get('SLURM_PROCID', 0))) == 0:
        with open(os.path.join(args.output_dir, 'config.yaml'), 'w') as stream:
            yaml.dump(config, stream)

    main(args, config)