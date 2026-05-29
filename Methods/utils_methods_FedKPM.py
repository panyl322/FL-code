from .utils_methods_FedKPM_C import train_FedKPM_C


def train_FedKPM(data_obj, act_prob, learning_rate, batch_size, epoch,
                 com_amount, print_per, weight_decay,
                 model_func, init_model, sch_step, sch_gamma,
                 save_period, suffix='', trial=True, data_path='', rand_seed=0,
                 lr_decay_per_round=1, **kwargs):
    """
    轻量版 FedKPM 包装函数。
    它和 train_FedKPM_C 使用同一套实现和同一组 fedkpm_ 参数，但默认设置为：
        fedkpm_layer_policy='late'：只在深层/高层计算 A/G。
        fedkpm_method_name='FedKPM'：日志和模型保存到 FedKPM 对应目录。
    如果需要做消融实验，仍然可以通过 kwargs 覆盖任意 fedkpm_ 参数。
    """
    kwargs.setdefault('fedkpm_layer_policy', 'late')
    kwargs.setdefault('fedkpm_method_name', 'FedKPM')
    return train_FedKPM_C(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model,
        sch_step=sch_step, sch_gamma=sch_gamma,
        save_period=save_period, suffix=suffix, trial=trial,
        data_path=data_path, rand_seed=rand_seed,
        lr_decay_per_round=lr_decay_per_round, **kwargs
    )
