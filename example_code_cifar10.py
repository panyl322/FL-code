import torch

from utils_general import *
from Methods import *

data_path = 'Folder/'

if __name__ == '__main__':
    n_client = 10

    data_obj = DatasetObject(dataset='CIFAR10', n_client=n_client, seed=20, rule='Dirichlet', rule_arg=0.6,
                             unbalanced_sgm=0,
                             data_path=data_path)

    model_name = 'Resnet18'  # Model type

    com_amount = 100
    save_period = 100
    weight_decay = 1e-3
    batch_size = 50
    # act_prob = 1
    act_prob = 0.4
    suffix = model_name
    lr_decay_per_round = 0.998

    epoch = 5
    alpha_coef = 0.1
    rho = 0.1
    learning_rate = 0.1
    print_per = epoch // 2
    beta = 0.1


    # Model function
    model_func = lambda: client_model(model_name)
    init_model = model_func()
    # Initalise the model for all methods with a random seed or load it from a saved initial model
    torch.manual_seed(37)
    if not os.path.exists('%sModel/%s/%s_init_mdl.pt' % (data_path, data_obj.name, model_name)):
        if not os.path.exists('%sModel/%s/' % (data_path, data_obj.name)):
            print("Create a new directory")
            os.makedirs('%sModel/%s/' % (data_path, data_obj.name))
        torch.save(init_model.state_dict(), '%sModel/%s/%s_init_mdl.pt' % (data_path, data_obj.name, model_name))
    else:
        # Load model
        init_model.load_state_dict(torch.load('%sModel/%s/%s_init_mdl.pt' % (data_path, data_obj.name, model_name)))

    print('FedAvg')
    [fed_mdls_sel, tst_perf_sel] = train_FedAvg(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('SCAFFOLD')
    n_data_per_client = np.concatenate(data_obj.clnt_x, axis=0).shape[0] / n_client
    n_iter_per_epoch = np.ceil(n_data_per_client / batch_size)
    n_minibatch = (epoch * n_iter_per_epoch).astype(np.int64)
    [fed_mdls_sel, tst_perf_sel] = train_SCAFFOLD(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, n_minibatch=n_minibatch,
        com_amount=com_amount, print_per=n_minibatch // 2, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    '''
    print('A_FedPD')
    [avg_cld_mdls, tst_cur_cld_perf] = train_A_FedPD(data_obj=data_obj, act_prob=act_prob,
                                                     learning_rate=learning_rate,
                                                     batch_size=batch_size, epoch=epoch,
                                                     com_amount=com_amount, print_per=print_per,
                                                     weight_decay=weight_decay,
                                                     model_func=model_func, init_model=init_model,
                                                     alpha_coef=alpha_coef, rho=rho,
                                                     sch_step=1, sch_gamma=1, save_period=save_period,
                                                     suffix=suffix, trial=False,
                                                     data_path=data_path,
                                                     lr_decay_per_round=lr_decay_per_round)

    print('A_FedPD_SGD')
    [avg_cld_mdls, tst_cur_cld_perf] = train_A_FedPD_SGD(data_obj=data_obj, act_prob=act_prob,
                                                         learning_rate=learning_rate,
                                                         batch_size=batch_size, epoch=epoch,
                                                         com_amount=com_amount, print_per=print_per,
                                                         weight_decay=weight_decay,
                                                         model_func=model_func, init_model=init_model,
                                                         alpha_coef=alpha_coef, rho=rho,
                                                         sch_step=1, sch_gamma=1, save_period=save_period,
                                                         suffix=suffix, trial=False,
                                                         data_path=data_path,
                                                         lr_decay_per_round=lr_decay_per_round)


    print('FedDyn')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedDyn(data_obj=data_obj, act_prob=act_prob,
                                                    learning_rate=learning_rate,
                                                    batch_size=batch_size, epoch=epoch,
                                                    com_amount=com_amount, print_per=print_per,
                                                    weight_decay=weight_decay,
                                                    model_func=model_func, init_model=init_model,
                                                    alpha_coef=alpha_coef,
                                                    sch_step=1, sch_gamma=1, save_period=save_period,
                                                    suffix=suffix, trial=False,
                                                    data_path=data_path,
                                                    lr_decay_per_round=lr_decay_per_round)

    print('FedDyn_CP')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedDyn_CP(data_obj=data_obj, act_prob=act_prob,
                                                       learning_rate=learning_rate,beta=beta,
                                                       batch_size=batch_size, epoch=epoch,
                                                       com_amount=com_amount, print_per=print_per,
                                                       weight_decay=weight_decay,
                                                       model_func=model_func, init_model=init_model,
                                                       alpha_coef=alpha_coef,
                                                       sch_step=1, sch_gamma=1, save_period=save_period,
                                                       suffix=suffix, trial=False,
                                                       data_path=data_path,
                                                       lr_decay_per_round=lr_decay_per_round)

    print('FedDC')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedDC(data_obj=data_obj, act_prob=act_prob,
                                                   n_minibatch=n_minibatch,
                                                   learning_rate=learning_rate, batch_size=batch_size,
                                                   epoch=epoch,
                                                   com_amount=com_amount, print_per=print_per,
                                                   weight_decay=weight_decay,
                                                   model_func=model_func, init_model=init_model,
                                                   alpha_coef=alpha_coef,
                                                   sch_step=1, sch_gamma=1, save_period=save_period,
                                                   suffix=suffix, trial=False,
                                                   data_path=data_path,
                                                   lr_decay_per_round=lr_decay_per_round)

    print('FedDC_CP')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedDC_CP(data_obj=data_obj, act_prob=act_prob,
                                                      n_minibatch=n_minibatch,
                                                      learning_rate=learning_rate, batch_size=batch_size,
                                                      epoch=epoch,
                                                      com_amount=com_amount, print_per=print_per,
                                                      weight_decay=weight_decay,
                                                      model_func=model_func, init_model=init_model,
                                                      alpha_coef=alpha_coef,beta=beta,
                                                      sch_step=1, sch_gamma=1, save_period=save_period,
                                                      suffix=suffix, trial=False,
                                                      data_path=data_path,
                                                      lr_decay_per_round=lr_decay_per_round)

    print('FedSpeed')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedSpeed(data_obj=data_obj, act_prob=act_prob,
                                                      learning_rate=learning_rate,
                                                      batch_size=batch_size, epoch=epoch,
                                                      com_amount=com_amount, print_per=print_per,
                                                      weight_decay=weight_decay,
                                                      model_func=model_func, init_model=init_model,
                                                      alpha_coef=alpha_coef, rho=rho,
                                                      sch_step=1, sch_gamma=1,
                                                      save_period=save_period,
                                                      suffix=suffix, trial=False,
                                                      data_path=data_path,
                                                      lr_decay_per_round=lr_decay_per_round)

    print('FedSpeed_CP')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedSpeed_CP(data_obj=data_obj, act_prob=act_prob,
                                                         learning_rate=learning_rate,beta=beta,
                                                         batch_size=batch_size, epoch=epoch,
                                                         com_amount=com_amount, print_per=print_per,
                                                         weight_decay=weight_decay,
                                                         model_func=model_func, init_model=init_model,
                                                         alpha_coef=alpha_coef, rho=rho,
                                                         sch_step=1, sch_gamma=1,
                                                         save_period=save_period,
                                                         suffix=suffix, trial=False,
                                                         data_path=data_path,
                                                         lr_decay_per_round=lr_decay_per_round)

    print('FedSMOO')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedSMOO(data_obj=data_obj, act_prob=act_prob,
                                                     learning_rate=learning_rate,
                                                     batch_size=batch_size, epoch=epoch,
                                                     com_amount=com_amount, print_per=print_per,
                                                     weight_decay=weight_decay,
                                                     model_func=model_func, init_model=init_model,
                                                     alpha_coef=alpha_coef, rho=rho,
                                                     sch_step=1, sch_gamma=1,
                                                     save_period=save_period,
                                                     suffix=suffix, trial=False,
                                                     data_path=data_path,
                                                     lr_decay_per_round=lr_decay_per_round)

    print('FedSMOO_CP')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedSMOO_CP(data_obj=data_obj, act_prob=act_prob,
                                                        learning_rate=learning_rate,beta=beta,
                                                        batch_size=batch_size, epoch=epoch,
                                                        com_amount=com_amount, print_per=print_per,
                                                        weight_decay=weight_decay,
                                                        model_func=model_func, init_model=init_model,
                                                        alpha_coef=alpha_coef, rho=rho,
                                                        sch_step=1, sch_gamma=1,
                                                        save_period=save_period,
                                                        suffix=suffix, trial=False,
                                                        data_path=data_path,
                                                        lr_decay_per_round=lr_decay_per_round)

    print('FedGloss')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedGloss(data_obj=data_obj, act_prob=act_prob,
                                                      learning_rate=learning_rate,
                                                      batch_size=batch_size, epoch=epoch,
                                                      com_amount=com_amount, print_per=print_per,
                                                      weight_decay=weight_decay,
                                                      model_func=model_func, init_model=init_model,
                                                      rho=rho, rho_l=0.05, eta=0.01, beta=beta,
                                                      sch_step=1, sch_gamma=1, save_period=save_period,
                                                      suffix=suffix, trial=False,
                                                      data_path=data_path,
                                                      lr_decay_per_round=lr_decay_per_round)

    print('FedGloss_CP')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedGloss_CP(data_obj=data_obj, act_prob=act_prob,
                                                         learning_rate=learning_rate,beta=beta,
                                                         batch_size=batch_size, epoch=epoch,
                                                         com_amount=com_amount, print_per=print_per,
                                                         weight_decay=weight_decay,
                                                         model_func=model_func, init_model=init_model,
                                                         rho=rho, rho_l=0.05, eta=0.01,
                                                         sch_step=1, sch_gamma=1, save_period=save_period,
                                                         suffix=suffix, trial=False,
                                                         data_path=data_path,
                                                         lr_decay_per_round=lr_decay_per_round)

    print('FedLESAM_D')
    [fed_mdls_sel, tst_perf_sel] = train_FedLESAM_D(
        data_obj=data_obj, act_prob=act_prob, rho=0.1,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, sch_step=1, sch_gamma=1,
        save_period=save_period, alpha_coef=alpha_coef, suffix=suffix, trial=False,
        data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('FedLESAM_D_CP')
    [fed_mdls_sel, tst_perf_sel] = train_FedLESAM_D_CP(
        data_obj=data_obj, act_prob=act_prob, rho=0.1,beta=beta,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, sch_step=1, sch_gamma=1,
        save_period=save_period, alpha_coef=alpha_coef, suffix=suffix, trial=False,
        data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('FedDisco')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedDisco(data_obj=data_obj, act_prob=act_prob,
                                                      learning_rate=learning_rate,
                                                      batch_size=batch_size, epoch=epoch,
                                                      com_amount=com_amount, print_per=print_per,
                                                      weight_decay=weight_decay,
                                                      model_func=model_func, init_model=init_model,
                                                      alpha_coef=alpha_coef,
                                                      sch_step=1, sch_gamma=1,
                                                      save_period=save_period,
                                                      suffix=suffix, trial=False,
                                                      data_path=data_path,
                                                      lr_decay_per_round=lr_decay_per_round)

    print('FedDisco_CP')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedDisco_CP(data_obj=data_obj, act_prob=act_prob,
                                                         learning_rate=learning_rate,beta=beta,
                                                         batch_size=batch_size, epoch=epoch,
                                                         com_amount=com_amount, print_per=print_per,
                                                         weight_decay=weight_decay,
                                                         model_func=model_func, init_model=init_model,
                                                         alpha_coef=alpha_coef,
                                                         sch_step=1, sch_gamma=1,
                                                         save_period=save_period,
                                                         suffix=suffix, trial=False,
                                                         data_path=data_path,
                                                         lr_decay_per_round=lr_decay_per_round)

    print('FedGamma')
    [fed_mdls_sel, tst_perf_sel] = train_FedGamma(data_obj=data_obj, act_prob=act_prob,
                                                  learning_rate=learning_rate, rho=rho, epoch=epoch,
                                                  batch_size=batch_size, n_minibatch=n_minibatch,
                                                  com_amount=com_amount, print_per=n_minibatch // 2,
                                                  weight_decay=weight_decay,
                                                  model_func=model_func, init_model=init_model,
                                                  sch_step=1, sch_gamma=1, save_period=save_period,
                                                  suffix=suffix,
                                                  trial=False, data_path=data_path,
                                                  lr_decay_per_round=lr_decay_per_round)
    print('FedGamma_CP')
    [fed_mdls_sel, tst_perf_sel] = train_FedGamma_CP(data_obj=data_obj, act_prob=act_prob,
                                                     learning_rate=learning_rate, rho=rho, epoch=epoch,beta=beta,
                                                     batch_size=batch_size, n_minibatch=n_minibatch,
                                                     com_amount=com_amount, print_per=n_minibatch // 2,
                                                     weight_decay=weight_decay,
                                                     model_func=model_func, init_model=init_model,
                                                     sch_step=1, sch_gamma=1, save_period=save_period,
                                                     suffix=suffix,
                                                     trial=False, data_path=data_path,
                                                     lr_decay_per_round=lr_decay_per_round)
    

    print('FedPM')
    [fed_mdls_sel, tst_perf_sel] = train_FedPM(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)
    
    print('FedCBD')
    [fed_mdls_sel, tst_perf_sel] = train_FedCBD(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)
    
    '''
    print('FedKPM-C')
    [fed_mdls_sel, tst_perf_sel] = train_FedKPM_C(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)


