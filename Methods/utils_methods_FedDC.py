import numpy as np
import time
from utils_libs import *
from utils_general import *
from Model.utils_models import *
from tensorboardX import SummaryWriter
from collections import Counter
from .utils_methods_FedCVC import DualCompensationModule



def train_FedDC(data_obj, act_prob, n_minibatch, 
                learning_rate, batch_size, epoch, com_amount, print_per, 
                weight_decay, model_func, init_model, alpha_coef, 
                sch_step, sch_gamma, save_period, 
                suffix='', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1):
    # Generate valid suffix using the general function
    base_params = {
        'alpha': alpha_coef,
        'S': save_period,
        'F': act_prob,
        'Lr': learning_rate,
        'sch_step': sch_step,
        'sch_gamma': sch_gamma,
        'B': batch_size,
        'E': epoch,
        'W': weight_decay,
        'a': alpha_coef,
        'seed': rand_seed,
        'lrdecay': lr_decay_per_round
    }
    suffix = generate_valid_suffix('FedDC', base_params) + suffix

    n_client = data_obj.n_client
    clnt_x = data_obj.clnt_x;
    clnt_y = data_obj.clnt_y

    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list / np.sum(weight_list) * n_client
    
    # Ensure model save directory exists
    model_dir = os.path.normpath(os.path.join(data_path, 'Model', data_obj.name, suffix))
    os.makedirs(model_dir, exist_ok=True)

    n_save_instances = int(com_amount / save_period)

    avg_cld_mdls = list(range(n_save_instances))

    tst_cur_cld_perf = np.zeros((com_amount, 4))  # [loss, acc, comm_cost, elapsed_time]
    residual_metrics = np.zeros((com_amount, 4))

    n_par = len(get_mdl_params([model_func()])[0])

    parameter_drifts = np.zeros((n_client, n_par)).astype('float32')
    init_par_list = get_mdl_params([init_model], n_par)[0]
    clnt_params_list = np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)  # n_client X n_par
    clnt_models = list(range(n_client))
    saved_itr = -1

    ###
    state_gadient_diffs = np.zeros((n_client + 1, n_par)).astype('float32')  # including cloud state

    # writer object is for tensorboard visualization, comment out if not needed
    writer, log_dir = create_summary_writer('FedDC', data_path, data_obj.name, suffix, trial)

    if not trial:
        # Check if there are past saved iterates
        for i in range(com_amount):
            if os.path.exists('%sModel/%s/%s/cld_avg_%dcom.pt'
                              % (data_path, data_obj.name, suffix, i + 1)):
                saved_itr = i


                fed_cld = model_func()
                fed_cld.load_state_dict(
                    torch.load('%sModel/%s/%s/cld_avg_%dcom.pt' % (data_path, data_obj.name, suffix, i + 1)))
                fed_cld.eval()
                fed_cld = fed_cld.to(device)

                # Freeze model
                for params in fed_cld.parameters():
                    params.requires_grad = False

                avg_cld_mdls[saved_itr // save_period] = fed_cld

                if os.path.exists(
                        '%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (data_path, data_obj.name, suffix, (i + 1))):
                    loaded_perf = np.load(
                        '%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (data_path, data_obj.name, suffix, (i + 1)))
                    if loaded_perf.shape[1] == 2:
                        tst_cur_cld_perf[:i+1, :2] = loaded_perf
                        tst_cur_cld_perf[:i+1, 2:] = 0
                    else:
                        tst_cur_cld_perf[:i+1] = loaded_perf
                    parameter_drifts = np.load(
                        '%sModel/%s/%s/%d_hist_params_diffs.npy' % (data_path, data_obj.name, suffix, i + 1))
                    clnt_params_list = np.load(
                        '%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, i + 1))

    if (trial) or (
    not os.path.exists('%sModel/%s/%s/cld_avg_%dcom.pt' % (data_path, data_obj.name, suffix, com_amount))):

        if saved_itr == -1:
            cur_cld_model = model_func().to(device)
            cur_cld_model.load_state_dict(copy.deepcopy(dict(init_model.named_parameters())))
            cld_mdl_param = get_mdl_params([cur_cld_model], n_par)[0]

        else:
            cur_cld_model = model_func().to(device)
            cur_cld_model.load_state_dict(copy.deepcopy(dict(fed_cld.named_parameters())))
            cld_mdl_param = get_mdl_params([cur_cld_model], n_par)[0]
        prev_global_param = cld_mdl_param.copy()
        prev_global_dual = np.zeros_like(prev_global_param)

        # Initialize communication and time tracking
        training_start_time = time.time()
        total_model_transfers = 0  # Track number of model-size transfers

        for i in range(saved_itr + 1, com_amount):
            inc_seed = 0
            while (True):
                np.random.seed(i + rand_seed + inc_seed)
                act_list = np.random.uniform(size=n_client)
                act_clients = act_list <= act_prob
                selected_clnts = np.sort(np.where(act_clients)[0])
                unselected_clnts = np.sort(np.where(act_clients == False)[0])
                inc_seed += 1
                if len(selected_clnts) != 0:
                    break

            global_mdl = torch.tensor(cld_mdl_param, dtype=torch.float32, device=device)  # Theta
            del clnt_models
            clnt_models = list(range(n_client))
            delta_g_sum = np.zeros(n_par)

            for clnt in selected_clnts:
                print('---- Training client %d' % clnt)
                trn_x = clnt_x[clnt]
                trn_y = clnt_y[clnt]
                clnt_models[clnt] = model_func().to(device)
                model = clnt_models[clnt]
                model.load_state_dict(copy.deepcopy(dict(cur_cld_model.named_parameters())))
                for params in model.parameters():
                    params.requires_grad = True
                local_update_last = state_gadient_diffs[clnt]  # delta theta_i
                global_update_last = state_gadient_diffs[-1] / weight_list[clnt]  # delta theta
                alpha = alpha_coef / weight_list[clnt]
                hist_i = torch.tensor(parameter_drifts[clnt], dtype=torch.float32, device=device)  # h_i
                alpha=alpha*(1/math.sqrt(saved_itr+2))
                clnt_models[clnt] = train_model_FedDC(model, model_func, alpha, local_update_last, global_update_last,
                                                      global_mdl, hist_i,
                                                      trn_x, trn_y, learning_rate * (lr_decay_per_round ** i),
                                                      batch_size, epoch, print_per, weight_decay, data_obj.dataset,
                                                      sch_step, sch_gamma)
                curr_model_par = get_mdl_params([clnt_models[clnt]], n_par)[0]
                delta_param_curr = curr_model_par - cld_mdl_param
                parameter_drifts[clnt] += delta_param_curr
                beta = 1 / n_minibatch / learning_rate

                state_g = local_update_last - global_update_last + beta * (-delta_param_curr)
                delta_g_cur = (state_g - state_gadient_diffs[clnt]) * weight_list[clnt]
                delta_g_sum += delta_g_cur
                state_gadient_diffs[clnt] = state_g
                clnt_params_list[clnt] = curr_model_par

            avg_mdl_param_sel = np.mean(clnt_params_list[selected_clnts], axis=0)
            delta_g_cur = 1 / n_client * delta_g_sum
            state_gadient_diffs[-1] += delta_g_cur

            cld_mdl_param = avg_mdl_param_sel + np.mean(parameter_drifts, axis=0)

            avg_model_sel = set_client_from_params(model_func(), avg_mdl_param_sel)

            cur_cld_model = set_client_from_params(model_func().to(device), cld_mdl_param)

            #####
            # Calculate communication cost and elapsed time (after training, before evaluation)
            num_clients = len(selected_clnts)
            model_transfers = num_clients * 2  # FedDC: upload + download = 2x
            total_model_transfers += model_transfers
            cumulative_time = time.time() - training_start_time

            loss_tst, acc_tst = get_acc_loss(data_obj.tst_x, data_obj.tst_y,
                                             cur_cld_model, data_obj.dataset, 0)
            print("**** Round %3d, Acc: %.4f, Loss: %.4f, Transfers: %d model-sizes, Time: %.2f s"
                  % (i + 1, acc_tst, loss_tst, total_model_transfers, cumulative_time))
            tst_cur_cld_perf[i] = [loss_tst, acc_tst, total_model_transfers, cumulative_time]

            writer.add_scalar('Loss-test/Current_cloud', tst_cur_cld_perf[i][0]
                               , i
                               )

            writer.add_scalar('Accuracy-test/Current_cloud', tst_cur_cld_perf[i][1]
                               , i
                               )
            prev_global_dual = update_residual_metrics(residual_metrics, i, clnt_params_list, selected_clnts,
                                                       cld_mdl_param, prev_global_param, prev_global_dual)
            log_residual_scalars(writer, 'Current_cloud', residual_metrics[i], i)
            prev_global_param = cld_mdl_param.copy()

            if (not trial) and ((i + 1) % save_period == 0):
                torch.save(cur_cld_model.state_dict(), '%sModel/%s/%s/cld_avg_%dcom.pt'
                           % (data_path, data_obj.name, suffix, (i + 1)))

                np.save('%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        tst_cur_cld_perf[:i + 1])

                # save parameter_drifts

                np.save('%sModel/%s/%s/%d_hist_params_diffs.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        parameter_drifts)
                np.save('%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        clnt_params_list)

                if (i + 1) > save_period:
                    # Delete the previous saved array
                    os.remove('%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (
                    data_path, data_obj.name, suffix, i + 1 - save_period))

                    os.remove('%sModel/%s/%s/%d_hist_params_diffs.npy' % (
                    data_path, data_obj.name, suffix, i + 1 - save_period))
                    os.remove('%sModel/%s/%s/%d_clnt_params_list.npy' % (
                    data_path, data_obj.name, suffix, i + 1 - save_period))

            if ((i + 1) % save_period == 0):
                avg_cld_mdls[i // save_period] = cur_cld_model

    save_last_window_stats('FedDC', tst_cur_cld_perf[:, 0], tst_cur_cld_perf[:, 1], output_dir=log_dir)
    register_method_performance('FedDC', tst_cur_cld_perf[:, 0], tst_cur_cld_perf[:, 1], residual_metrics)

    return avg_cld_mdls, tst_cur_cld_perf




def train_model_FedDC(model, model_func, alpha, local_update_last, global_update_last, global_model_param, hist_i,
                      trn_x, trn_y,
                      learning_rate, batch_size, epoch, print_per,
                      weight_decay, dataset_name, sch_step, sch_gamma):
    n_trn = trn_x.shape[0]
    state_update_diff = torch.tensor(-local_update_last + global_update_last, dtype=torch.float32, device=device)
    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name), batch_size=batch_size,
                              shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    model.train();
    model = model.to(device)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch_step, gamma=sch_gamma)
    model.train()

    n_par = get_mdl_params([model_func()]).shape[1]

    for e in range(epoch):
        # Training
        epoch_loss = 0
        trn_gen_iter = trn_gen.__iter__()
        for i in range(int(np.ceil(n_trn / batch_size))):
            batch_x, batch_y = trn_gen_iter.__next__()
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            y_pred = model(batch_x)

            ## Get f_i estimate
            loss_f_i = loss_fn(y_pred, batch_y.reshape(-1).long())

            loss_f_i = loss_f_i / list(batch_y.size())[0]

            local_parameter = None
            for param in model.parameters():
                if not isinstance(local_parameter, torch.Tensor):
                    # Initially nothing to concatenate
                    local_parameter = param.reshape(-1)
                else:
                    local_parameter = torch.cat((local_parameter, param.reshape(-1)), 0)

            loss_cp = alpha / 2 * torch.sum(
                (local_parameter - (global_model_param - hist_i)) * (local_parameter - (global_model_param - hist_i)))
            loss_cg = torch.sum(local_parameter * state_update_diff)

            loss = loss_f_i + loss_cp + loss_cg
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                           max_norm=max_norm)  # Clip gradients to prevent exploding
            optimizer.step()
            epoch_loss += loss.item() * list(batch_y.size())[0]

        if (e + 1) % print_per == 0:
            epoch_loss /= n_trn
            if weight_decay != None:
                # Add L2 loss to complete f_i
                params = get_mdl_params([model], n_par)
                epoch_loss += (weight_decay) / 2 * np.sum(params * params)

            print("Epoch %3d, Training Loss: %.4f, LR: %.5f"
                  % (e + 1, epoch_loss, scheduler.get_last_lr()[0]))

            model.train()
        scheduler.step()

    # Freeze model
    for params in model.parameters():
        params.requires_grad = False
    model.eval()

    return model


def train_FedDC_CP(data_obj, act_prob, n_minibatch,
                   learning_rate, batch_size, epoch, com_amount, print_per,
                   weight_decay, model_func, init_model, alpha_coef, beta,
                   sch_step, sch_gamma, save_period,
                   suffix='', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1):
    """
    FedDC with Dual Compensation (FedDC-CP)

    结合FedDC的对偶梯度控制变量与FedCVC的对偶补偿机制。
    """
    base_params = {
        'alpha': alpha_coef,
        'beta': beta,
        'S': save_period,
        'F': act_prob,
        'Lr': learning_rate,
        'sch_step': sch_step,
        'sch_gamma': sch_gamma,
        'B': batch_size,
        'E': epoch,
        'W': weight_decay,
        'seed': rand_seed,
        'lrdecay': lr_decay_per_round
    }
    suffix = generate_valid_suffix('FedDC_CP', base_params) + suffix

    n_client = data_obj.n_client
    clnt_x = data_obj.clnt_x
    clnt_y = data_obj.clnt_y

    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list / np.sum(weight_list) * n_client

    model_dir = os.path.normpath(os.path.join(data_path, 'Model', data_obj.name, suffix))
    os.makedirs(model_dir, exist_ok=True)

    n_save_instances = int(com_amount / save_period)
    avg_cld_mdls = list(range(n_save_instances))

    tst_cur_cld_perf = np.zeros((com_amount, 4))  # [loss, acc, comm_cost, elapsed_time]
    residual_metrics = np.zeros((com_amount, 4))

    n_par = len(get_mdl_params([model_func()])[0])

    parameter_drifts = np.zeros((n_client, n_par)).astype('float32')
    init_par_list = get_mdl_params([init_model], n_par)[0]
    clnt_params_list = np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)
    clnt_models = list(range(n_client))
    saved_itr = -1

    state_gadient_diffs = np.zeros((n_client + 1, n_par)).astype('float32')

    # 初始化对偶补偿模块
    cp_module = DualCompensationModule(n_client, act_prob, beta)

    writer, log_dir = create_summary_writer('FedDC_CP', data_path, data_obj.name, suffix, trial)

    if not trial:
        for i in range(com_amount):
            if os.path.exists('%sModel/%s/%s/cld_avg_%dcom.pt' % (data_path, data_obj.name, suffix, i + 1)):
                saved_itr = i
                fed_cld = model_func()
                fed_cld.load_state_dict(torch.load('%sModel/%s/%s/cld_avg_%dcom.pt' % (data_path, data_obj.name, suffix, i + 1)))
                fed_cld.eval()
                fed_cld = fed_cld.to(device)
                for params in fed_cld.parameters():
                    params.requires_grad = False
                avg_cld_mdls[saved_itr // save_period] = fed_cld

                if os.path.exists('%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (data_path, data_obj.name, suffix, (i + 1))):
                    tst_cur_cld_perf[:i + 1] = np.load('%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (data_path, data_obj.name, suffix, (i + 1)))
                    parameter_drifts = np.load('%sModel/%s/%s/%d_hist_params_diffs.npy' % (data_path, data_obj.name, suffix, i + 1))
                    clnt_params_list = np.load('%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, i + 1))
                    state_gadient_diffs = np.load('%sModel/%s/%s/%d_state_gadient_diffs.npy' % (data_path, data_obj.name, suffix, i + 1))

                    cp_state_path = '%sModel/%s/%s/%d_cp_state.npy' % (data_path, data_obj.name, suffix, i + 1)
                    if os.path.exists(cp_state_path):
                        cp_module.load_state(cp_state_path)

    if (trial) or (not os.path.exists('%sModel/%s/%s/cld_avg_%dcom.pt' % (data_path, data_obj.name, suffix, com_amount))):
        if saved_itr == -1:
            cur_cld_model = model_func().to(device)
            cur_cld_model.load_state_dict(copy.deepcopy(dict(init_model.named_parameters())))
            cld_mdl_param = get_mdl_params([cur_cld_model], n_par)[0]
        else:
            cur_cld_model = model_func().to(device)
            cur_cld_model.load_state_dict(copy.deepcopy(dict(fed_cld.named_parameters())))
            cld_mdl_param = get_mdl_params([cur_cld_model], n_par)[0]
        prev_global_param = cld_mdl_param.copy()
        prev_global_dual = np.zeros_like(prev_global_param)

        # Initialize communication and time tracking
        training_start_time = time.time()
        total_model_transfers = 0  # Track number of model-size transfers

        for i in range(saved_itr + 1, com_amount):
            inc_seed = 0
            while True:
                np.random.seed(i + rand_seed + inc_seed)
                act_list = np.random.uniform(size=n_client)
                act_clients = act_list <= act_prob
                selected_clnts = np.sort(np.where(act_clients)[0])
                unselected_clnts = np.sort(np.where(act_clients == False)[0])
                inc_seed += 1
                if len(selected_clnts) != 0:
                    break

            print('Selected Clients: %s' % (', '.join(['%2d' % item for item in selected_clnts])))

            # 对偶补偿：更新未选中客户端
            cp_module.update_unselected_clients(unselected_clnts)

            global_mdl = torch.tensor(cld_mdl_param, dtype=torch.float32, device=device)
            del clnt_models
            clnt_models = list(range(n_client))
            delta_g_sum = np.zeros(n_par)

            for clnt in selected_clnts:
                print('---- Training client %d' % clnt)
                trn_x = clnt_x[clnt]
                trn_y = clnt_y[clnt]
                clnt_models[clnt] = model_func().to(device)
                model = clnt_models[clnt]
                model.load_state_dict(copy.deepcopy(dict(cur_cld_model.named_parameters())))
                for params in model.parameters():
                    params.requires_grad = True
                local_update_last = state_gadient_diffs[clnt]
                global_update_last = state_gadient_diffs[-1] / weight_list[clnt]
                alpha = alpha_coef / weight_list[clnt]
                hist_i = torch.tensor(parameter_drifts[clnt], dtype=torch.float32, device=device)
                alpha = alpha * (1 / math.sqrt(saved_itr + 2))
                clnt_models[clnt] = train_model_FedDC(model, model_func, alpha, local_update_last, global_update_last,
                                                      global_mdl, hist_i,
                                                      trn_x, trn_y, learning_rate * (lr_decay_per_round ** i),
                                                      batch_size, epoch, print_per, weight_decay, data_obj.dataset,
                                                      sch_step, sch_gamma)
                curr_model_par = get_mdl_params([clnt_models[clnt]], n_par)[0]
                delta_param_curr = curr_model_par - cld_mdl_param

                # 对偶补偿：使用补偿系数更新参数漂移
                parameter_drifts = cp_module.update_client_gradient(
                    clnt, curr_model_par, cld_mdl_param, parameter_drifts
                )

                beta_g = 1 / n_minibatch / learning_rate
                state_g = local_update_last - global_update_last + beta_g * (-delta_param_curr)
                delta_g_cur = (state_g - state_gadient_diffs[clnt]) * weight_list[clnt]
                delta_g_sum += delta_g_cur
                state_gadient_diffs[clnt] = state_g
                clnt_params_list[clnt] = curr_model_par

            avg_mdl_param_sel = np.mean(clnt_params_list[selected_clnts], axis=0)
            delta_g_cur = 1 / n_client * delta_g_sum
            state_gadient_diffs[-1] += delta_g_cur

            cld_mdl_param = avg_mdl_param_sel + np.mean(parameter_drifts, axis=0)

            avg_model_sel = set_client_from_params(model_func(), avg_mdl_param_sel)
            cur_cld_model = set_client_from_params(model_func().to(device), cld_mdl_param)

            loss_tst, acc_tst = get_acc_loss(data_obj.tst_x, data_obj.tst_y,
                                             cur_cld_model, data_obj.dataset, 0)

            # Calculate communication cost and elapsed time
            cumulative_time = time.time() - training_start_time
            model_transfers = 2 * len(selected_clnts)  # Upload + download for each selected client
            total_model_transfers += model_transfers

            print("**** Cur cld Communication %3d, Test Accuracy: %.4f, Loss: %.4f, Transfers: %d, Time: %.2fs"
                  % (i + 1, acc_tst, loss_tst, total_model_transfers, cumulative_time))
            tst_cur_cld_perf[i] = [loss_tst, acc_tst, total_model_transfers, cumulative_time]

            writer.add_scalar('Loss-test/Current_cloud', tst_cur_cld_perf[i][0], i)
            writer.add_scalar('Accuracy-test/Current_cloud', tst_cur_cld_perf[i][1], i)

            prev_global_dual = update_residual_metrics(residual_metrics, i, clnt_params_list, selected_clnts,
                                                       cld_mdl_param, prev_global_param, prev_global_dual)
            log_residual_scalars(writer, 'Current_cloud', residual_metrics[i], i)
            prev_global_param = cld_mdl_param.copy()

            if (not trial) and ((i + 1) % save_period == 0):
                torch.save(cur_cld_model.state_dict(), '%sModel/%s/%s/cld_avg_%dcom.pt'
                           % (data_path, data_obj.name, suffix, (i + 1)))
                np.save('%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        tst_cur_cld_perf[:i + 1])
                np.save('%sModel/%s/%s/%d_hist_params_diffs.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        parameter_drifts)
                np.save('%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        clnt_params_list)
                np.save('%sModel/%s/%s/%d_state_gadient_diffs.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        state_gadient_diffs)

                cp_state_path = '%sModel/%s/%s/%d_cp_state.npy' % (data_path, data_obj.name, suffix, i + 1)
                cp_module.save_state(cp_state_path)

                if (i + 1) > save_period:
                    os.remove('%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (data_path, data_obj.name, suffix, i + 1 - save_period))
                    os.remove('%sModel/%s/%s/%d_hist_params_diffs.npy' % (data_path, data_obj.name, suffix, i + 1 - save_period))
                    os.remove('%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, i + 1 - save_period))
                    os.remove('%sModel/%s/%s/%d_state_gadient_diffs.npy' % (data_path, data_obj.name, suffix, i + 1 - save_period))
                    os.remove('%sModel/%s/%s/%d_cp_state.npy' % (data_path, data_obj.name, suffix, i + 1 - save_period))

            if ((i + 1) % save_period == 0):
                avg_cld_mdls[i // save_period] = cur_cld_model

    save_last_window_stats('FedDC_CP', tst_cur_cld_perf[:, 0], tst_cur_cld_perf[:, 1], output_dir=log_dir)
    register_method_performance('FedDC_CP', tst_cur_cld_perf[:, 0], tst_cur_cld_perf[:, 1], residual_metrics)

    return avg_cld_mdls, tst_cur_cld_perf
