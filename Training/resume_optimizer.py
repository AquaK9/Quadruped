
import math


def restore_trainer(trainer, saved, *, configured_lr, use_configured_lr):
    trainer.load_state_dict(saved)
    if use_configured_lr:
        lr = float(configured_lr)
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError('Configured learning rate must be finite and positive')
        trainer.lr = lr
        for optimizer in (trainer.optimizer, trainer.estimator_optimizer):
            for group in optimizer.param_groups:
                group['lr'] = lr
    return {
        'configured_learning_rate': float(configured_lr),
        'saved_learning_rate': float(saved['lr']),
        'actor_critic_optimizer_lr': [g['lr'] for g in trainer.optimizer.param_groups],
        'state_estimator_optimizer_lr': [g['lr'] for g in trainer.estimator_optimizer.param_groups],
        'lr_source': 'config' if use_configured_lr else 'checkpoint',
    }
