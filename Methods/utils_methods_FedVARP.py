import numpy as np
from utils_libs import *
from utils_general import *
from Model.utils_models import *
from tensorboardX import SummaryWriter
from collections import Counter
from .utils_methods_FedCVC import DualCompensationModule



def train_FedVARP(data_obj, act_prob, learning_rate, batch_size, n_minibatch,
                  com_amount, print_per, weight_decay,
                  model_func, init_model, sch_step, sch_gamma,
                  save_period, suffix='', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1,
                  global_learning_rate=1):
    suffix = 'FedVARP_' + suffix
    suffix += '_S%d_F%f_Lr%f_%d_%f_B%d_K%d_W%f' % (
        save_period, act_prob, learning_rate, sch_step, sch_gamma, batch_size, n_minibatch, weight_decay)

    suffix += '_lrdecay%f' % lr_decay_per_round
    suffix += '_seed%d' % rand_seed

    n_client = data_obj.n_client

    clnt_x = data_obj.clnt_x;
    clnt_y = data_obj.clnt_y




    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list / np.sum(weight_list) * n_client  # normalize it

    if (not trial) and (not os.path.exists('%sModel/%s/%s' % (data_path, data_obj.name, suffix))):
        os.mkdir('%sModel/%s/%s' % (data_path, data_obj.name, suffix))

    n_save_instances = int(com_amount / save_period)
    fed_mdls_sel = list(range(n_save_instances))

    tst_perf_sel = np.zeros((com_amount, 2))
    residual_metrics = np.zeros((com_amount, 4))
    n_par = len(get_mdl_params([model_func()])[0])
    state_params = np.zeros((n_client + 1, n_par)).astype('float32')
    delta_params = np.zeros((n_client,n_par)).astype('float32')
    # state_params_diffs = np.zeros((n_client + 1, n_par)).astype('float32')  # including cloud state
    init_par_list = get_mdl_params([init_model], n_par)[0]
    clnt_params_list = np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)  # n_client X n_par

    saved_itr = -1
    # writer object is for tensorboard visualization, comment out if not needed
    writer = SummaryWriter('%sRuns_FedVARP/%s/%s' % (data_path, data_obj.name, suffix[:]))
    log_dir = os.path.join(writer.logdir, 'Logs') if hasattr(writer, 'logdir') and writer.logdir else 'Logs'

    if not trial:
        # Check if there are past saved iterates
        for i in range(com_amount):
            if os.path.exists('%sModel/%s/%s/%dcom_sel.pt' % (data_path, data_obj.name, suffix, i + 1)):
                saved_itr = i

                ###
                fed_model = model_func()
                fed_model.load_state_dict(torch.load('%sModel/%s/%s/%dcom_sel.pt'
                                                     % (data_path, data_obj.name, suffix, i + 1)))
                fed_model.eval()
                fed_model = fed_model.to(device)
                # Freeze model
                for params in fed_model.parameters():
                    params.requires_grad = False

                fed_mdls_sel[saved_itr // save_period] = fed_model

                if os.path.exists('%sModel/%s/%s/%dcom_tst_perf_sel.npy' % (data_path, data_obj.name, suffix, (i + 1))):


                    tst_perf_sel[:i + 1] = np.load(
                        '%sModel/%s/%s/%dcom_tst_perf_sel.npy' % (data_path, data_obj.name, suffix, (i + 1)))

                    clnt_params_list = np.load('%sModel/%s/%s/%d_clnt_params_list.npy' % (
                        data_path, data_obj.name, suffix, i + 1))  # Get state_params_diffs
                    state_params = np.load(
                        '%sModel/%s/%s/%d_state_params.npy' % (data_path, data_obj.name, suffix, i + 1))
    if (trial) or (not os.path.exists('%sModel/%s/%s/%dcom_sel.pt' % (data_path, data_obj.name, suffix, com_amount))):
        clnt_models = list(range(n_client))
        if saved_itr == -1:
            avg_model = model_func().to(device)
            avg_model.load_state_dict(copy.deepcopy(dict(init_model.named_parameters())))
        else:
            # Load recent one
            avg_model = model_func().to(device)
            avg_model.load_state_dict(torch.load('%sModel/%s/%s/%dcom_sel.pt'
                                                 % (data_path, data_obj.name, suffix, (saved_itr + 1))))

        prev_global_param = get_mdl_params([avg_model], n_par)[0]
        prev_global_dual = np.zeros_like(prev_global_param)
        for i in range(saved_itr + 1, com_amount):
            # Train if doesn't exist
            ### Fix randomness
            inc_seed = 0
            while (True):
                np.random.seed(i + rand_seed + inc_seed)
                act_list = np.random.uniform(size=n_client)
                act_clients = act_list <= act_prob
                selected_clnts = np.sort(np.where(act_clients)[0])
                unselected_clnts = np.sort(np.where(act_clients == False)[0])
                inc_seed += 1
                # Choose at least one client in each synch
                if len(selected_clnts) != 0:
                    break

            print('Selected Clients: %s' % (', '.join(['%2d' % item for item in selected_clnts])))

            del clnt_models

            clnt_models = list(range(n_client))
            delta_c_sum = np.zeros(n_par)
            prev_params = get_mdl_params([avg_model], n_par)[0] # global params
            global_mdl = torch.tensor(prev_params, dtype=torch.float32, device=device)  # Theta

            for clnt in selected_clnts:
                print('---- Training client %d' % clnt)
                trn_x = clnt_x[clnt]
                trn_y = clnt_y[clnt]

                clnt_models[clnt] = model_func().to(device)

                clnt_models[clnt].load_state_dict(copy.deepcopy(dict(avg_model.named_parameters())))

                for params in clnt_models[clnt].parameters():
                    params.requires_grad = True

                clnt_models[clnt] = train_fedvarp_mdl(clnt_models[clnt], model_func, trn_x,
                                                       trn_y,
                                                       learning_rate * (lr_decay_per_round ** i), batch_size,
                                                       n_minibatch, print_per,
                                                       weight_decay, data_obj.dataset, sch_step, sch_gamma)

                curr_model_param = get_mdl_params([clnt_models[clnt]], n_par)[0]  #w_i^(t,tau)
                delta_params[clnt] = (prev_params - curr_model_param) / n_minibatch / learning_rate
                clnt_params_list[clnt] = curr_model_param
            for clnt in unselected_clnts:
                delta_params[clnt] = state_params[clnt]
            delta_global_params = state_params[-1] + np.mean((delta_params[selected_clnts] - state_params[selected_clnts]), axis=0)
            avg_model_params = prev_params - learning_rate * n_minibatch * delta_global_params
            avg_model = set_client_from_params(model_func().to(device), avg_model_params)

            state_params[-1] += np.mean((delta_params - state_params[:-1]),axis=0)
            state_params[:-1] = delta_params[:]


            ###
            loss_tst, acc_tst = get_acc_loss(data_obj.tst_x, data_obj.tst_y,
                                             avg_model, data_obj.dataset, 0)
            tst_perf_sel[i] = [loss_tst, acc_tst]

            print("**** Communication sel %3d, Test Accuracy: %.4f, Loss: %.4f"
                  % (i + 1, acc_tst, loss_tst))

            writer.add_scalar('Loss-test/Sel_clients', tst_perf_sel[i][0]
                               , i
                               )

            writer.add_scalar('Accuracy-test/Sel_clients', tst_perf_sel[i][1]
                               , i
                               )
            current_global_param = get_mdl_params([avg_model], n_par)[0]
            prev_global_dual = update_residual_metrics(residual_metrics, i, clnt_params_list, selected_clnts,
                                                       current_global_param, prev_global_param, prev_global_dual)
            log_residual_scalars(writer, 'Sel_clients', residual_metrics[i], i)
            prev_global_param = current_global_param.copy()

            # Freeze model
            for params in avg_model.parameters():
                params.requires_grad = False
            if (not trial) and ((i + 1) % save_period == 0):
                torch.save(avg_model.state_dict(), '%sModel/%s/%s/%dcom_sel.pt'
                           % (data_path, data_obj.name, suffix, (i + 1)))

                np.save('%sModel/%s/%s/%dcom_tst_perf_sel.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        tst_perf_sel[:i + 1])

                np.save('%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        clnt_params_list)
                # save state_params_diffs
                np.save('%sModel/%s/%s/%d_state_params.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        state_params)

                if (i + 1) > save_period:
                    if os.path.exists('%sModel/%s/%s/%dcom_tst_perf_sel.npy' % (
                            data_path, data_obj.name, suffix, i + 1 - save_period)):
                        os.remove('%sModel/%s/%s/%dcom_tst_perf_sel.npy' % (
                            data_path, data_obj.name, suffix, i + 1 - save_period))

                        os.remove('%sModel/%s/%s/%d_clnt_params_list.npy' % (
                            data_path, data_obj.name, suffix, i + 1 - save_period))
                        os.remove('%sModel/%s/%s/%d_state_params.npy' % (
                            data_path, data_obj.name, suffix, i + 1 - save_period))
            if ((i + 1) % save_period == 0):
                fed_mdls_sel[i // save_period] = avg_model

    save_last_window_stats('FedVARP', tst_perf_sel[:, 0], tst_perf_sel[:, 1], output_dir=log_dir)
    register_method_performance('FedVARP', tst_perf_sel[:, 0], tst_perf_sel[:, 1], residual_metrics)

    return fed_mdls_sel, tst_perf_sel




def train_fedvarp_mdl(model, model_func, trn_x, trn_y,
                       learning_rate, batch_size, n_minibatch, print_per,
                       weight_decay, dataset_name, sch_step, sch_gamma):
    n_trn = trn_x.shape[0]

    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name), batch_size=batch_size,
                              shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    model.train();
    model = model.to(device)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch_step, gamma=sch_gamma)
    model.train()

    n_par = get_mdl_params([model_func()]).shape[1]

    n_iter_per_epoch = int(np.ceil(n_trn / batch_size))
    epoch = np.ceil(n_minibatch / n_iter_per_epoch).astype(np.int64)

    count_step = 0
    is_done = False

    step_loss = 0;
    n_data_step = 0
    for e in range(epoch):
        # Training
        ###
        if is_done:
            break
        ###

        trn_gen_iter = trn_gen.__iter__()
        for i in range(int(np.ceil(n_trn / batch_size))):
            ####
            count_step += 1
            if count_step > n_minibatch:
                is_done = True
                break
            ###
            batch_x, batch_y = trn_gen_iter.__next__()
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            y_pred = model(batch_x)

            ## Get f_i estimate
            loss_f_i = loss_fn(y_pred, batch_y.reshape(-1).long())
            loss_f_i = loss_f_i / list(batch_y.size())[0]

            # Get linear penalty on the current parameter estimates
            local_par_list = None
            for param in model.parameters():
                if not isinstance(local_par_list, torch.Tensor):
                    # Initially nothing to concatenate
                    local_par_list = param.reshape(-1)
                else:
                    local_par_list = torch.cat((local_par_list, param.reshape(-1)), 0)

            # loss_algo = torch.sum(local_par_list * state_params_diff)

            # loss = loss_f_i + loss_algo
            loss = loss_f_i

            ###
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                           max_norm=max_norm)  # Clip gradients to prevent exploding
            optimizer.step()
            step_loss += loss.item() * list(batch_y.size())[0];
            n_data_step += list(batch_y.size())[0]

            if (count_step) % print_per == 0:
                step_loss /= n_data_step
                if weight_decay != None:
                    # Add L2 loss to complete f_i
                    params = get_mdl_params([model], n_par)
                    step_loss += (weight_decay) / 2 * np.sum(params * params)

                print("Step %3d, Training Loss: %.4f, LR: %.5f"
                      % (count_step, step_loss, scheduler.get_last_lr()[0]))
                step_loss = 0;
                n_data_step = 0

            model.train()
        scheduler.step()

    # Freeze model
    for params in model.parameters():
        params.requires_grad = False
    model.eval()

    return model


def train_FedVARP_CP(data_obj, act_prob, learning_rate, batch_size, epoch, com_amount, print_per,
                     weight_decay, model_func, init_model, alpha_coef, beta,  # beta is the CP coefficient
                     sch_step, sch_gamma, save_period,
                     suffix='', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1,
                     global_learning_rate=1):
    """
    FedVARP with Dual Compensation (FedVARP-CP)

    Combines FedVARP's variance reduction with the dual compensation mechanism from FedCVC
    to better handle client selection bias in federated learning.

    Args:
        beta: Dual compensation coefficient (controls compensation strength)
    """
    suffix = 'FedVARP_CP_' + suffix
    suffix += '_S%d_F%f_Lr%f_%d_%f_B%d_E%d_W%f_a%f_b%f' % (
        save_period, act_prob, learning_rate, sch_step, sch_gamma, batch_size, epoch, weight_decay, alpha_coef, beta)

    suffix += '_lrdecay%f' % lr_decay_per_round
    suffix += '_seed%d' % rand_seed

    n_client = data_obj.n_client

    clnt_x = data_obj.clnt_x
    clnt_y = data_obj.clnt_y

    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list / np.sum(weight_list) * n_client  # normalize it

    if (not trial) and (not os.path.exists('%sModel/%s/%s' % (data_path, data_obj.name, suffix))):
        os.mkdir('%sModel/%s/%s' % (data_path, data_obj.name, suffix))

    n_save_instances = int(com_amount / save_period)
    fed_mdls_sel = list(range(n_save_instances))

    tst_perf_sel = np.zeros((com_amount, 2))
    residual_metrics = np.zeros((com_amount, 4))
    n_par = len(get_mdl_params([model_func()])[0])
    state_params = np.zeros((n_client + 1, n_par)).astype('float32')
    delta_params = np.zeros((n_client, n_par)).astype('float32')
    init_par_list = get_mdl_params([init_model], n_par)[0]
    clnt_params_list = np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)  # n_client X n_par

    # Initialize Dual Compensation Module
    cp_module = DualCompensationModule(n_client, act_prob, beta)

    saved_itr = -1
    # writer object is for tensorboard visualization, comment out if not needed
    writer = SummaryWriter('%sRuns_FedVARP_CP/%s/%s' % (data_path, data_obj.name, suffix[:]))
    log_dir = os.path.join(writer.logdir, 'Logs') if hasattr(writer, 'logdir') and writer.logdir else 'Logs'

    if not trial:
        # Check if there are past saved iterates
        for i in range(com_amount):
            if os.path.exists('%sModel/%s/%s/%dcom_sel.pt' % (data_path, data_obj.name, suffix, i + 1)):
                saved_itr = i

                fed_model = model_func()
                fed_model.load_state_dict(torch.load('%sModel/%s/%s/%dcom_sel.pt'
                                                     % (data_path, data_obj.name, suffix, i + 1)))
                fed_model.eval()
                fed_model = fed_model.to(device)
                # Freeze model
                for params in fed_model.parameters():
                    params.requires_grad = False

                fed_mdls_sel[saved_itr // save_period] = fed_model

                if os.path.exists('%sModel/%s/%s/%dcom_tst_perf_sel.npy' % (data_path, data_obj.name, suffix, (i + 1))):
                    tst_perf_sel[:i + 1] = np.load(
                        '%sModel/%s/%s/%dcom_tst_perf_sel.npy' % (data_path, data_obj.name, suffix, (i + 1)))

                    clnt_params_list = np.load('%sModel/%s/%s/%d_clnt_params_list.npy' % (
                        data_path, data_obj.name, suffix, i + 1))
                    state_params = np.load(
                        '%sModel/%s/%s/%d_state_params.npy' % (data_path, data_obj.name, suffix, i + 1))

                    # Load CP module state
                    cp_state_path = '%sModel/%s/%s/%d_cp_state.npy' % (data_path, data_obj.name, suffix, i + 1)
                    if os.path.exists(cp_state_path):
                        cp_module.load_state(cp_state_path)

    if (trial) or (not os.path.exists('%sModel/%s/%s/%dcom_sel.pt' % (data_path, data_obj.name, suffix, com_amount))):
        clnt_models = list(range(n_client))
        if saved_itr == -1:
            avg_model = model_func().to(device)
            avg_model.load_state_dict(copy.deepcopy(dict(init_model.named_parameters())))
        else:
            # Load recent one
            avg_model = model_func().to(device)
            avg_model.load_state_dict(torch.load('%sModel/%s/%s/%dcom_sel.pt'
                                                 % (data_path, data_obj.name, suffix, (saved_itr + 1))))

        prev_global_param = get_mdl_params([avg_model], n_par)[0]
        prev_global_dual = np.zeros_like(prev_global_param)

        # Initialize communication and time tracking
        training_start_time = time.time()
        total_model_transfers = 0  # Track number of model-size transfers

        for i in range(saved_itr + 1, com_amount):
            # Train if doesn't exist
            ### Fix randomness
            inc_seed = 0
            while (True):
                np.random.seed(i + rand_seed + inc_seed)
                act_list = np.random.uniform(size=n_client)
                act_clients = act_list <= act_prob
                selected_clnts = np.sort(np.where(act_clients)[0])
                unselected_clnts = np.sort(np.where(act_clients == False)[0])
                inc_seed += 1
                # Choose at least one client in each synch
                if len(selected_clnts) != 0:
                    break

            print('Selected Clients: %s' % (', '.join(['%2d' % item for item in selected_clnts])))

            # Update dual steps for unselected clients
            cp_module.update_unselected_clients(unselected_clnts)

            del clnt_models

            clnt_models = list(range(n_client))
            delta_c_sum = np.zeros(n_par)
            prev_params = get_mdl_params([avg_model], n_par)[0]  # global params
            global_mdl = torch.tensor(prev_params, dtype=torch.float32, device=device)  # Theta

            for clnt in selected_clnts:
                print('---- Training client %d' % clnt)
                trn_x = clnt_x[clnt]
                trn_y = clnt_y[clnt]

                clnt_models[clnt] = model_func().to(device)

                clnt_models[clnt].load_state_dict(copy.deepcopy(dict(avg_model.named_parameters())))

                for params in clnt_models[clnt].parameters():
                    params.requires_grad = True

                clnt_models[clnt] = train_fedvarp_cp_mdl(clnt_models[clnt], model_func, trn_x,
                                                         trn_y,
                                                         learning_rate * (lr_decay_per_round ** i), batch_size,
                                                         epoch, print_per,
                                                         weight_decay, data_obj.dataset, sch_step, sch_gamma,
                                                         alpha_coef, prev_params, state_params[clnt])

                curr_model_param = get_mdl_params([clnt_models[clnt]], n_par)[0]  # w_i^(t,tau)
                delta_params[clnt] = (prev_params - curr_model_param) / epoch / learning_rate
                clnt_params_list[clnt] = curr_model_param

                # Use CP module to update historical parameter differences with dual compensation
                state_params[clnt] = cp_module.update_client_gradient(clnt, curr_model_param, prev_params, state_params[clnt])

            for clnt in unselected_clnts:
                delta_params[clnt] = state_params[clnt]

            delta_global_params = state_params[-1] + np.mean((delta_params[selected_clnts] - state_params[selected_clnts]), axis=0)
            avg_model_params = prev_params - learning_rate * epoch * delta_global_params
            avg_model = set_client_from_params(model_func().to(device), avg_model_params)

            state_params[-1] += np.mean((delta_params - state_params[:-1]), axis=0)
            state_params[:-1] = delta_params[:]

            ###
            loss_tst, acc_tst = get_acc_loss(data_obj.tst_x, data_obj.tst_y,
                                             avg_model, data_obj.dataset, 0)
            tst_perf_sel[i] = [loss_tst, acc_tst]

            print("**** Communication sel %3d, Test Accuracy: %.4f, Loss: %.4f"
                  % (i + 1, acc_tst, loss_tst))

            writer.add_scalar('Loss-test/Sel_clients', tst_perf_sel[i][0]
                               , i
                               )

            writer.add_scalar('Accuracy-test/Sel_clients', tst_perf_sel[i][1]
                               , i
                               )
            current_global_param = get_mdl_params([avg_model], n_par)[0]
            prev_global_dual = update_residual_metrics(residual_metrics, i, clnt_params_list, selected_clnts,
                                                       current_global_param, prev_global_param, prev_global_dual)
            log_residual_scalars(writer, 'Sel_clients', residual_metrics[i], i)
            prev_global_param = current_global_param.copy()

            # Freeze model
            for params in avg_model.parameters():
                params.requires_grad = False
            if (not trial) and ((i + 1) % save_period == 0):
                torch.save(avg_model.state_dict(), '%sModel/%s/%s/%dcom_sel.pt'
                           % (data_path, data_obj.name, suffix, (i + 1)))

                np.save('%sModel/%s/%s/%dcom_tst_perf_sel.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        tst_perf_sel[:i + 1])

                np.save('%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        clnt_params_list)
                # save state_params
                np.save('%sModel/%s/%s/%d_state_params.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        state_params)

                # Save CP module state
                cp_state_path = '%sModel/%s/%s/%d_cp_state.npy' % (data_path, data_obj.name, suffix, (i + 1))
                cp_module.save_state(cp_state_path)

                if (i + 1) > save_period:
                    if os.path.exists('%sModel/%s/%s/%dcom_tst_perf_sel.npy' % (
                            data_path, data_obj.name, suffix, i + 1 - save_period)):
                        os.remove('%sModel/%s/%s/%dcom_tst_perf_sel.npy' % (
                            data_path, data_obj.name, suffix, i + 1 - save_period))

                        os.remove('%sModel/%s/%s/%d_clnt_params_list.npy' % (
                            data_path, data_obj.name, suffix, i + 1 - save_period))
                        os.remove('%sModel/%s/%s/%d_state_params.npy' % (
                            data_path, data_obj.name, suffix, i + 1 - save_period))
                        os.remove('%sModel/%s/%s/%d_cp_state.npy' % (
                            data_path, data_obj.name, suffix, i + 1 - save_period))

            if ((i + 1) % save_period == 0):
                fed_mdls_sel[i // save_period] = avg_model

    save_last_window_stats('FedVARP_CP', tst_perf_sel[:, 0], tst_perf_sel[:, 1], output_dir=log_dir)
    register_method_performance('FedVARP_CP', tst_perf_sel[:, 0], tst_perf_sel[:, 1], residual_metrics)

    return fed_mdls_sel, tst_perf_sel


def train_fedvarp_cp_mdl(model, model_func, trn_x, trn_y,
                         learning_rate, batch_size, epoch, print_per,
                         weight_decay, dataset_name, sch_step, sch_gamma,
                         alpha_coef, global_params, state_params_clnt):
    """
    Training function for FedVARP-CP with proximal term
    """
    n_trn = trn_x.shape[0]

    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name), batch_size=batch_size,
                              shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    model.train()
    model = model.to(device)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch_step, gamma=sch_gamma)
    model.train()

    n_par = get_mdl_params([model_func()]).shape[1]

    n_iter_per_epoch = int(np.ceil(n_trn / batch_size))

    for e in range(epoch):
        # Training
        trn_gen_iter = trn_gen.__iter__()
        for i in range(int(np.ceil(n_trn / batch_size))):
            batch_x, batch_y = trn_gen_iter.__next__()
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            y_pred = model(batch_x)

            ## Get f_i estimate
            loss_f_i = loss_fn(y_pred, batch_y.reshape(-1).long())
            loss_f_i = loss_f_i / list(batch_y.size())[0]

            # Get linear penalty on the current parameter estimates (proximal term)
            local_par_list = None
            for param in model.parameters():
                if not isinstance(local_par_list, torch.Tensor):
                    # Initially nothing to concatenate
                    local_par_list = param.reshape(-1)
                else:
                    local_par_list = torch.cat((local_par_list, param.reshape(-1)), 0)

            # Add proximal term for FedVARP
            loss_algo = (alpha_coef / 2) * torch.sum((local_par_list - torch.tensor(global_params, dtype=torch.float32, device=device)) ** 2)

            loss = loss_f_i + loss_algo

            ###
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                           max_norm=max_norm)  # Clip gradients to prevent exploding
            optimizer.step()

        if (e + 1) % print_per == 0:
            if weight_decay != None:
                # Add L2 loss to complete f_i
                params = get_mdl_params([model], n_par)
                step_loss = (weight_decay) / 2 * np.sum(params * params)
            else:
                step_loss = 0

            print("Epoch %3d, Training Loss (with proximal), LR: %.5f"
                  % (e + 1, scheduler.get_last_lr()[0]))

        model.train()
        scheduler.step()

    # Freeze model
    for params in model.parameters():
        params.requires_grad = False
    model.eval()

    return model
