
import numpy as np
import time

from optimizer.LESAM_D import LESAM_D
from utils_libs import *
from utils_general import *
from Model.utils_models import *
from tensorboardX import SummaryWriter
from collections import Counter
from .utils_methods_FedCVC import DualCompensationModule



def train_FedLESAM_D(data_obj, act_prob,
                 learning_rate, batch_size, epoch, com_amount, print_per,
                 weight_decay, model_func, init_model, alpha_coef,rho,
                 sch_step, sch_gamma, save_period,
                 suffix='', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1):
    # Generate valid suffix using the general function
    base_params = {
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
    suffix = generate_valid_suffix('FedLESAM_D', base_params) + suffix

    n_client = data_obj.n_client
    clnt_x = data_obj.clnt_x;
    clnt_y = data_obj.clnt_y



    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list / np.sum(weight_list) * n_client

    # Ensure model save directory exists
    model_dir = os.path.normpath(os.path.join(data_path, 'Model', data_obj.name, suffix))
    os.makedirs(model_dir, exist_ok=True)

    n_save_instances = int(com_amount / save_period)
    avg_cld_mdls = list(range(n_save_instances))  # Cloud models

    tst_cur_cld_perf = np.zeros((com_amount, 4))  # [loss, acc, comm_cost, elapsed_time]
    residual_metrics = np.zeros((com_amount, 4))

    n_par = len(get_mdl_params([model_func()])[0])

    hist_params_diffs = np.zeros((n_client, n_par)).astype('float32')
    cld_update_param = np.zeros(n_par).astype('float32')
    g_update = None

    init_par_list = get_mdl_params([init_model], n_par)[0]
    clnt_update_list = np.zeros(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)
    clnt_params_list = np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)  # n_client X n_par
    clnt_models = list(range(n_client))
    saved_itr = -1

    # writer object is for tensorboard visualization, comment out if not needed
    writer, log_dir = create_summary_writer('FedLESAM_D', data_path, data_obj.name, suffix, trial)

    if not trial:
        # Check if there are past saved iterates
        for i in range(com_amount):
            if os.path.exists('%sModel/%s/%s/cld_avg_%dcom.pt'
                              % (data_path, data_obj.name, suffix, i + 1)):
                saved_itr = i

                ####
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

                    tst_cur_cld_perf[:i + 1] = np.load(
                        '%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (data_path, data_obj.name, suffix, (i + 1)))

                    # Get hist_params_diffs
                    hist_params_diffs = np.load(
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
        prev_global_param = cld_mdl_param.copy()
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
            cld_mdl_param_tensor = torch.tensor(cld_mdl_param, dtype=torch.float32, device=device)

            del clnt_models
            clnt_models = list(range(n_client))

            for clnt in selected_clnts:
                # Train locally
                print('---- Training client %d' % clnt)
                trn_x = clnt_x[clnt]
                trn_y = clnt_y[clnt]

                clnt_models[clnt] = model_func().to(device)

                model = clnt_models[clnt]
                # Warm start from current avg model
                model.load_state_dict(copy.deepcopy(dict(cur_cld_model.named_parameters())))
                for params in model.parameters():
                    params.requires_grad = True
                # Scale down
                alpha_coef_adpt = alpha_coef / weight_list[clnt]  # adaptive alpha coef
                hist_params_diffs_curr = torch.tensor(hist_params_diffs[clnt], dtype=torch.float32, device=device)
                clnt_models[clnt] = train_model_FedLESAM_D(model, model_func, alpha_coef_adpt,
                                                    cld_mdl_param_tensor, hist_params_diffs_curr,g_update,
                                                    trn_x, trn_y, learning_rate * (lr_decay_per_round ** i),rho,
                                                    batch_size, epoch, print_per, weight_decay,
                                                    data_obj.dataset, sch_step, sch_gamma)
                curr_model_par = get_mdl_params([clnt_models[clnt]], n_par)[0]
                # No need to scale up hist terms. They are -\nabla/alpha and alpha is already scaled.
                # print('d is {}'.format(d))
                hist_params_diffs[clnt] += (curr_model_par - cld_mdl_param)  # local drift
                clnt_params_list[clnt] = curr_model_par
                clnt_update_list[clnt] = (curr_model_par - cld_mdl_param)


            avg_mdl_param_sel = np.mean(clnt_params_list[selected_clnts], axis=0)

            cld_update_param = np.mean(clnt_update_list[selected_clnts],axis=0) + np.mean(hist_params_diffs,axis=0)
            cld_update_model = set_client_from_params(model_func().to(device),cld_update_param)
            g_update = get_mdl_params([cld_update_model])

            cld_mdl_param = avg_mdl_param_sel + np.mean(hist_params_diffs, axis=0) #1/N

            cur_cld_model = set_client_from_params(model_func().to(device), cld_mdl_param)

            # Update all clients to the new global model for next round
            for clnt_idx in range(n_client):
                clnt_params_list[clnt_idx] = cld_mdl_param.copy()

            #####





            #####

            # Calculate communication cost and elapsed time
            num_clients = len(selected_clnts)
            model_transfers = num_clients * 2  # FedLESAM_D: upload + download = 2x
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

                # save hist_params_diffs

                np.save('%sModel/%s/%s/%d_hist_params_diffs.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        hist_params_diffs)
                np.save('%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        clnt_params_list)

                if (i + 1) > save_period:
                    # Delete the previous saved arrays

                    os.remove('%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (
                    data_path, data_obj.name, suffix, i + 1 - save_period))

                    os.remove('%sModel/%s/%s/%d_hist_params_diffs.npy' % (
                    data_path, data_obj.name, suffix, i + 1 - save_period))
                    os.remove('%sModel/%s/%s/%d_clnt_params_list.npy' % (
                    data_path, data_obj.name, suffix, i + 1 - save_period))

            if ((i + 1) % save_period == 0):
                avg_cld_mdls[i // save_period] = cur_cld_model



    save_last_window_stats('FedLESAM', tst_cur_cld_perf[:, 0], tst_cur_cld_perf[:, 1], output_dir=log_dir)
    register_method_performance('FedLESAM', tst_cur_cld_perf[:, 0], tst_cur_cld_perf[:, 1], residual_metrics)

    return avg_cld_mdls, tst_cur_cld_perf
#
#
#
def train_FedLESAM(data_obj, act_prob,
                 learning_rate, batch_size, epoch, com_amount, print_per,
                 weight_decay, model_func, init_model, alpha_coef,rho,
                 sch_step, sch_gamma, save_period,
                 suffix='', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1):
    suffix = 'FedLESAM' + suffix
    suffix += '_S%d_F%f_Lr%f_%d_%f_B%d_E%d_W%f_a%f' % (
    save_period, act_prob, learning_rate, sch_step, sch_gamma, batch_size, epoch, weight_decay, alpha_coef)
    suffix += '_seed%d' % rand_seed
    suffix += '_lrdecay%f' % lr_decay_per_round

    n_client = data_obj.n_client
    clnt_x = data_obj.clnt_x;
    clnt_y = data_obj.clnt_y



    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list / np.sum(weight_list) * n_client
    if (not trial) and (not os.path.exists('%sModel/%s/%s' % (data_path, data_obj.name, suffix))):
        os.mkdir('%sModel/%s/%s' % (data_path, data_obj.name, suffix))

    n_save_instances = int(com_amount / save_period)
    avg_cld_mdls = list(range(n_save_instances))  # Cloud models

    tst_cur_cld_perf = np.zeros((com_amount, 4))  # [loss, acc, comm_cost, elapsed_time]
    residual_metrics = np.zeros((com_amount, 4))

    n_par = len(get_mdl_params([model_func()])[0])

    cld_update_param = np.zeros(n_par).astype('float32')
    g_update = None

    init_par_list = get_mdl_params([init_model], n_par)[0]
    clnt_update_list = np.zeros(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)
    clnt_params_list = np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)  # n_client X n_par
    clnt_models = list(range(n_client))
    saved_itr = -1

    # writer object is for tensorboard visualization, comment out if not needed
    writer = SummaryWriter('%sRuns_FedLESAM/%s/%s' % (data_path, data_obj.name, suffix[:]))
    log_dir = os.path.join(writer.logdir, 'Logs') if hasattr(writer, 'logdir') and writer.logdir else 'Logs'

    if not trial:
        # Check if there are past saved iterates
        for i in range(com_amount):
            if os.path.exists('%sModel/%s/%s/cld_avg_%dcom.pt'
                              % (data_path, data_obj.name, suffix, i + 1)):
                saved_itr = i

                ####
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

                    tst_cur_cld_perf[:i + 1] = np.load(
                        '%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (data_path, data_obj.name, suffix, (i + 1)))

                    # Get hist_params_diffs
                    hist_params_diffs = np.load(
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
            cld_mdl_param_tensor = torch.tensor(cld_mdl_param, dtype=torch.float32, device=device)

            del clnt_models
            clnt_models = list(range(n_client))

            for clnt in selected_clnts:
                # Train locally
                print('---- Training client %d' % clnt)
                trn_x = clnt_x[clnt]
                trn_y = clnt_y[clnt]

                clnt_models[clnt] = model_func().to(device)

                model = clnt_models[clnt]
                # Warm start from current avg model
                model.load_state_dict(copy.deepcopy(dict(cur_cld_model.named_parameters())))
                for params in model.parameters():
                    params.requires_grad = True
                # Scale down
                alpha_coef_adpt = alpha_coef / weight_list[clnt]  # adaptive alpha coef
                clnt_models[clnt] = train_model_FedLESAM(model, model_func, alpha_coef_adpt,
                                                    g_update,
                                                    trn_x, trn_y, learning_rate * (lr_decay_per_round ** i),rho,
                                                    batch_size, epoch, print_per, weight_decay,
                                                    data_obj.dataset, sch_step, sch_gamma)
                curr_model_par = get_mdl_params([clnt_models[clnt]], n_par)[0]
                # No need to scale up hist terms. They are -\nabla/alpha and alpha is already scaled.
                # print('d is {}'.format(d))

                clnt_params_list[clnt] = curr_model_par
                clnt_update_list[clnt] = (curr_model_par - cld_mdl_param)

            avg_mdl_param_sel = np.mean(clnt_params_list[selected_clnts], axis=0)

            cld_update_param = np.mean(clnt_update_list[selected_clnts],axis=0)
            cld_update_model = set_client_from_params(model_func().to(device),cld_update_param)
            g_update = get_mdl_params([cld_update_model])

            cld_mdl_param = avg_mdl_param_sel #1/N

            cur_cld_model = set_client_from_params(model_func().to(device), cld_mdl_param)

            #####





            #####

            # Calculate communication cost and elapsed time
            num_clients = len(selected_clnts)
            model_transfers = num_clients * 2  # FedLESAM_D: upload + download = 2x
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

                # save hist_params_diffs

                np.save('%sModel/%s/%s/%d_hist_params_diffs.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        hist_params_diffs)
                np.save('%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        clnt_params_list)

                if (i + 1) > save_period:
                    # Delete the previous saved arrays

                    os.remove('%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (
                    data_path, data_obj.name, suffix, i + 1 - save_period))

                    os.remove('%sModel/%s/%s/%d_hist_params_diffs.npy' % (
                    data_path, data_obj.name, suffix, i + 1 - save_period))
                    os.remove('%sModel/%s/%s/%d_clnt_params_list.npy' % (
                    data_path, data_obj.name, suffix, i + 1 - save_period))

            if ((i + 1) % save_period == 0):
                avg_cld_mdls[i // save_period] = cur_cld_model

    return avg_cld_mdls, tst_cur_cld_perf




def train_model_FedLESAM_D(model, model_func, alpha_coef, cld_mdl_param, hist_params_diff, g_update, trn_x, trn_y,
                           learning_rate, rho, batch_size, epoch, print_per,
                           weight_decay, dataset_name, sch_step, sch_gamma):
    n_trn = trn_x.shape[0]

    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name), batch_size=batch_size,
                              shuffle=True)

    # loss_fn = torch.nn.CrossEntropyLoss(reduction='mean')

    def loss_dyn(predictions, labels, param_list, delta_list, lamb):
        return torch.nn.functional.cross_entropy(predictions, labels, reduction='mean') + torch.sum(
            param_list * delta_list) * lamb

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay + alpha_coef)
    rho_optimizer = LESAM_D(model.parameters(), optimizer, rho=rho)

    model.train()
    model = model.to(device)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch_step, gamma=sch_gamma)
    model.train()

    n_par = get_mdl_params([model_func()]).shape[1]
    delta_list = hist_params_diff - cld_mdl_param

    for e in range(epoch):
        # Training
        epoch_loss = 0
        trn_gen_iter = trn_gen.__iter__()
        for i in range(int(np.ceil(n_trn / batch_size))):
            batch_x, batch_y = trn_gen_iter.__next__()
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device).reshape(-1).long()
            rho_optimizer.paras = [batch_x, batch_y, loss_dyn, model, delta_list, alpha_coef]
            rho_optimizer.step(g_update)

            # Get linear penalty on the current parameter estimates

            ###
            # optimizer.zero_grad()
            # loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                           max_norm=max_norm)  # Clip gradients to prevent exploding
            optimizer.step()
            # epoch_loss += loss.item() * list(batch_y.size())[0]

        if (e + 1) % print_per == 0:
            epoch_loss /= n_trn
            if weight_decay != None:
                # Add L2 loss to complete f_i
                params = get_mdl_params([model], n_par)
                epoch_loss += (alpha_coef + weight_decay) / 2 * np.sum(params * params)

            print("Epoch %3d, Training Loss: %.4f, LR: %.5f"
                  % (e + 1, epoch_loss, scheduler.get_last_lr()[0]))

            model.train()
        scheduler.step()

    # Freeze model
    for params in model.parameters():
        params.requires_grad = False
    model.eval()

    return model


def train_model_FedLESAM(model, model_func, alpha_coef, cld_update_param, trn_x, trn_y,
                         learning_rate, rho, batch_size, epoch, print_per,
                         weight_decay, dataset_name, sch_step, sch_gamma):
    n_trn = trn_x.shape[0]

    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name), batch_size=batch_size,
                              shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='mean')

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay + alpha_coef)
    rho_optimizer = LESAM_D(model.parameters(), optimizer, rho=rho)

    model.train()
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
            batch_y = batch_y.to(device).reshape(-1).long()
            rho_optimizer.paras = [batch_x, batch_y, loss_fn, model]
            rho_optimizer.step(cld_update_param)

            ###
            # optimizer.zero_grad()
            # loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                           max_norm=max_norm)  # Clip gradients to prevent exploding
            optimizer.step()
            # epoch_loss += loss.item() * list(batch_y.size())[0]

        if (e + 1) % print_per == 0:
            epoch_loss /= n_trn
            if weight_decay != None:
                # Add L2 loss to complete f_i
                params = get_mdl_params([model], n_par)
                epoch_loss += (alpha_coef + weight_decay) / 2 * np.sum(params * params)

            print("Epoch %3d, Training Loss: %.4f, LR: %.5f"
                  % (e + 1, epoch_loss, scheduler.get_last_lr()[0]))

            model.train()
        scheduler.step()

    # Freeze model
    for params in model.parameters():
        params.requires_grad = False
    model.eval()

    return model


def train_model_FedLESAM_S(model, model_func, alpha_coef, state_params_diff, cld_update_param, trn_x, trn_y,
                           learning_rate, rho, batch_size, epoch, print_per,
                           weight_decay, dataset_name, sch_step, sch_gamma):
    n_trn = trn_x.shape[0]

    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name), batch_size=batch_size,
                              shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='mean')

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay + alpha_coef)
    rho_optimizer = LESAM_D(model.parameters(), optimizer, rho=rho)

    model.train()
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
            batch_y = batch_y.to(device).reshape(-1).long()
            rho_optimizer.paras = [batch_x, batch_y, loss_fn, model]
            rho_optimizer.step(cld_update_param)

            # Get linear penalty on the current parameter estimates
            local_par_list = None
            for param in model.parameters():
                if not isinstance(local_par_list, torch.Tensor):
                    # Initially nothing to concatenate
                    local_par_list = param.reshape(-1)
                else:
                    local_par_list = torch.cat((local_par_list, param.reshape(-1)), 0)

            loss_correct = torch.sum(local_par_list * state_params_diff)

            loss_correct.backward()

            ###
            # optimizer.zero_grad()
            # loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                           max_norm=max_norm)  # Clip gradients to prevent exploding
            optimizer.step()
            # epoch_loss += loss.item() * list(batch_y.size())[0]

        if (e + 1) % print_per == 0:
            epoch_loss /= n_trn
            if weight_decay != None:
                # Add L2 loss to complete f_i
                params = get_mdl_params([model], n_par)
                epoch_loss += (alpha_coef + weight_decay) / 2 * np.sum(params * params)

            print("Epoch %3d, Training Loss: %.4f, LR: %.5f"
                  % (e + 1, epoch_loss, scheduler.get_last_lr()[0]))

            model.train()
        scheduler.step()

    # Freeze model
    for params in model.parameters():
        params.requires_grad = False
    model.eval()

    return model


def train_FedLESAM_D_CP(data_obj, act_prob,
                       learning_rate, batch_size, epoch, com_amount, print_per,
                       weight_decay, model_func, init_model, alpha_coef, rho, beta,
                       sch_step, sch_gamma, save_period,
                       suffix='', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1):
    """
    FedLESAM-D with Dual Compensation (CP) from FedCVC.

    This function combines the LESAM_D optimizer with the DualCompensationModule
    to handle client participation more effectively by compensating for unselected clients.

    Args:
        beta: Dual compensation coefficient (controls compensation strength for unselected clients)
    """
    # Generate valid suffix using the general function
    base_params = {
        'S': save_period,
        'F': act_prob,
        'Lr': learning_rate,
        'sch_step': sch_step,
        'sch_gamma': sch_gamma,
        'B': batch_size,
        'E': epoch,
        'W': weight_decay,
        'a': alpha_coef,
        'b': beta,
        'seed': rand_seed,
        'lrdecay': lr_decay_per_round
    }
    suffix = generate_valid_suffix('FedLESAM_D_CP', base_params) + suffix

    n_client = data_obj.n_client
    clnt_x = data_obj.clnt_x
    clnt_y = data_obj.clnt_y

    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list / np.sum(weight_list) * n_client

    # Initialize Dual Compensation Module
    cp_module = DualCompensationModule(n_client, act_prob, beta)

    # Ensure model save directory exists
    model_dir = os.path.normpath(os.path.join(data_path, 'Model', data_obj.name, suffix))
    os.makedirs(model_dir, exist_ok=True)

    n_save_instances = int(com_amount / save_period)
    avg_cld_mdls = list(range(n_save_instances))  # Cloud models

    tst_cur_cld_perf = np.zeros((com_amount, 4))  # [loss, acc, comm_cost, elapsed_time]
    residual_metrics = np.zeros((com_amount, 4))

    n_par = len(get_mdl_params([model_func()])[0])

    hist_params_diffs = np.zeros((n_client, n_par)).astype('float32')
    cld_update_param = np.zeros(n_par).astype('float32')
    g_update = None

    init_par_list = get_mdl_params([init_model], n_par)[0]
    clnt_update_list = np.zeros(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)
    clnt_params_list = np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)  # n_client X n_par
    clnt_models = list(range(n_client))
    saved_itr = -1

    # writer object for tensorboard visualization
    writer, log_dir = create_summary_writer('FedLESAM_D_CP', data_path, data_obj.name, suffix, trial)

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

                    tst_cur_cld_perf[:i + 1] = np.load(
                        '%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (data_path, data_obj.name, suffix, (i + 1)))

                    # Get hist_params_diffs
                    hist_params_diffs = np.load(
                        '%sModel/%s/%s/%d_hist_params_diffs.npy' % (data_path, data_obj.name, suffix, i + 1))
                    clnt_params_list = np.load(
                        '%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, i + 1))

                    # Load CP module state if exists
                    cp_state_path = '%sModel/%s/%s/%d_cp_state.npy' % (data_path, data_obj.name, suffix, (i + 1))
                    if os.path.exists(cp_state_path):
                        cp_module.load_state(cp_state_path)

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
            # Train if doesn't exist
            # Fix randomness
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

            # Update unselected clients in CP module
            cp_module.update_unselected_clients(unselected_clnts)

            print('Selected Clients: %s' % (', '.join(['%2d' % item for item in selected_clnts])))
            cld_mdl_param_tensor = torch.tensor(cld_mdl_param, dtype=torch.float32, device=device)

            del clnt_models
            clnt_models = list(range(n_client))

            for clnt in selected_clnts:
                # Train locally
                print('---- Training client %d' % clnt)
                trn_x = clnt_x[clnt]
                trn_y = clnt_y[clnt]

                clnt_models[clnt] = model_func().to(device)

                model = clnt_models[clnt]
                # Warm start from current avg model
                model.load_state_dict(copy.deepcopy(dict(cur_cld_model.named_parameters())))
                for params in model.parameters():
                    params.requires_grad = True
                # Scale down
                alpha_coef_adpt = alpha_coef / weight_list[clnt]  # adaptive alpha coef
                hist_params_diffs_curr = torch.tensor(hist_params_diffs[clnt], dtype=torch.float32, device=device)
                clnt_models[clnt] = train_model_FedLESAM_D(model, model_func, alpha_coef_adpt,
                                                    cld_mdl_param_tensor, hist_params_diffs_curr, g_update,
                                                    trn_x, trn_y, learning_rate * (lr_decay_per_round ** i), rho,
                                                    batch_size, epoch, print_per, weight_decay,
                                                    data_obj.dataset, sch_step, sch_gamma)
                curr_model_par = get_mdl_params([clnt_models[clnt]], n_par)[0]

                # Update client gradient using CP module
                hist_params_diffs = cp_module.update_client_gradient(clnt, curr_model_par, cld_mdl_param, hist_params_diffs)

                clnt_params_list[clnt] = curr_model_par
                clnt_update_list[clnt] = (curr_model_par - cld_mdl_param)

            avg_mdl_param_sel = np.mean(clnt_params_list[selected_clnts], axis=0)

            cld_update_param = np.mean(clnt_update_list[selected_clnts], axis=0) + np.mean(hist_params_diffs, axis=0)
            cld_update_model = set_client_from_params(model_func().to(device), cld_update_param)
            g_update = get_mdl_params([cld_update_model])

            cld_mdl_param = avg_mdl_param_sel + np.mean(hist_params_diffs, axis=0)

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

                # save hist_params_diffs
                np.save('%sModel/%s/%s/%d_hist_params_diffs.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        hist_params_diffs)
                np.save('%sModel/%s/%s/%d_clnt_params_list.npy' % (data_path, data_obj.name, suffix, (i + 1)),
                        clnt_params_list)

                # Save CP module state
                cp_module.save_state('%sModel/%s/%s/%d_cp_state.npy' % (data_path, data_obj.name, suffix, (i + 1)))

                if (i + 1) > save_period:
                    # Delete the previous saved arrays
                    os.remove('%sModel/%s/%s/%d_com_tst_cur_cld_perf.npy' % (
                        data_path, data_obj.name, suffix, i + 1 - save_period))

                    os.remove('%sModel/%s/%s/%d_hist_params_diffs.npy' % (
                        data_path, data_obj.name, suffix, i + 1 - save_period))
                    os.remove('%sModel/%s/%s/%d_clnt_params_list.npy' % (
                        data_path, data_obj.name, suffix, i + 1 - save_period))

                    cp_state_old = '%sModel/%s/%s/%d_cp_state.npy' % (data_path, data_obj.name, suffix, i + 1 - save_period)
                    if os.path.exists(cp_state_old):
                        os.remove(cp_state_old)

            if ((i + 1) % save_period == 0):
                avg_cld_mdls[i // save_period] = cur_cld_model

    save_last_window_stats('FedLESAM_D_CP', tst_cur_cld_perf[:, 0], tst_cur_cld_perf[:, 1], output_dir=log_dir)
    register_method_performance('FedLESAM_D_CP', tst_cur_cld_perf[:, 0], tst_cur_cld_perf[:, 1], residual_metrics)

    return avg_cld_mdls, tst_cur_cld_perf
