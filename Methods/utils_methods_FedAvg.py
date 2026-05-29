import numpy as np
import time
from utils_libs import *
from utils_general import *
from Model.utils_models import *
from tensorboardX import SummaryWriter
from collections import Counter





def train_FedAvg(data_obj, act_prob ,learning_rate, batch_size, epoch,
                                     com_amount, print_per, weight_decay,
                                     model_func, init_model, sch_step, sch_gamma,
                                     save_period, suffix = '', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1):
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
        'lrdecay': lr_decay_per_round,
        'seed': rand_seed
    }
    suffix = generate_valid_suffix('FedAvg', base_params) + suffix

    n_client=data_obj.n_client

    clnt_x = data_obj.clnt_x; clnt_y=data_obj.clnt_y

    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list.reshape((n_client, 1))
    
    # Ensure model save directory exists
    model_dir = os.path.normpath(os.path.join(data_path, 'Model', data_obj.name, suffix))
    os.makedirs(model_dir, exist_ok=True)

    n_save_instances = int(com_amount / save_period)
    fed_mdls_sel = list(range(n_save_instances))

    tst_perf_sel = np.zeros((com_amount, 4))  # [loss, acc, comm_cost, elapsed_time]
    residual_metrics = np.zeros((com_amount, 4))
    n_par = len(get_mdl_params([model_func()])[0])

    init_par_list=get_mdl_params([init_model], n_par)[0]
    clnt_params_list=np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1) # n_client X n_par

    saved_itr = -1
    # writer object is for tensorboard visualization, comment out if not needed
    writer, log_dir = create_summary_writer('FedAvg', data_path, data_obj.name, suffix, trial)

    if not trial:
        # Check if there are past saved iterates
        for i in range(com_amount):
            if os.path.exists('%sModel/%s/%s/%dcom_sel.pt' %(data_path, data_obj.name, suffix, i+1)):
                saved_itr = i

                ###
                fed_model = model_func()
                fed_model.load_state_dict(torch.load('%sModel/%s/%s/%dcom_sel.pt'
                               %(data_path, data_obj.name, suffix, i+1)))
                fed_model.eval()
                fed_model = fed_model.to(device)
                # Freeze model
                for params in fed_model.parameters():
                    params.requires_grad = False

                fed_mdls_sel[saved_itr//save_period] = fed_model

                if os.path.exists('%sModel/%s/%s/%dcom_tst_perf_sel.npy' %(data_path, data_obj.name, suffix, (i+1))):
                    loaded_perf = np.load('%sModel/%s/%s/%dcom_tst_perf_sel.npy' %(data_path, data_obj.name, suffix, (i+1)))
                    # Handle both old format (2 columns) and new format (4 columns)
                    if loaded_perf.shape[1] == 2:
                        tst_perf_sel[:i+1, :2] = loaded_perf
                        tst_perf_sel[:i+1, 2:] = 0  # Set comm_cost and time to 0 for old data
                    else:
                        tst_perf_sel[:i+1] = loaded_perf
                    clnt_params_list = np.load('%sModel/%s/%s/%d_clnt_params_list.npy' %(data_path, data_obj.name, suffix, i+1))


    if (trial) or (not os.path.exists('%sModel/%s/%s/%dcom_sel.pt' %(data_path, data_obj.name, suffix, com_amount))):
        clnt_models = list(range(n_client))
        if saved_itr == -1:
            avg_model = model_func().to(device)
            avg_model.load_state_dict(copy.deepcopy(dict(init_model.named_parameters())))

            all_model = model_func().to(device)
            all_model.load_state_dict(copy.deepcopy(dict(init_model.named_parameters())))

        else:
            # Load recent one
            avg_model = model_func().to(device)
            avg_model.load_state_dict(torch.load('%sModel/%s/%s/%dcom_sel.pt'
                       %(data_path, data_obj.name, suffix, (saved_itr+1))))

        prev_global_param = get_mdl_params([avg_model], n_par)[0]
        prev_global_dual = np.zeros_like(prev_global_param)

        # Initialize communication and time tracking
        training_start_time = time.time()
        total_model_transfers = 0  # Track number of model-size transfers

        for i in range(saved_itr+1, com_amount):
            # Train if doesn't exist
            ### Fix randomness
            inc_seed = 0
            while(True):
                np.random.seed(i + rand_seed + inc_seed)
                act_list    = np.random.uniform(size=n_client)
                act_clients = act_list <= act_prob
                selected_clnts = np.sort(np.where(act_clients)[0])
                inc_seed += 1
                # Choose at least one client in each synch
                if len(selected_clnts) != 0:
                    break

            print('Selected Clients: %s' %(', '.join(['%2d' %item for item in selected_clnts])))

            del clnt_models
            clnt_models = list(range(n_client))
            for clnt in selected_clnts:
                print('---- Training client %d' %clnt)
                trn_x = clnt_x[clnt]
                trn_y = clnt_y[clnt]
                tst_x = False
                tst_y = False


                clnt_models[clnt] = model_func().to(device)
                clnt_models[clnt].load_state_dict(copy.deepcopy(dict(avg_model.named_parameters())))

                for params in clnt_models[clnt].parameters():
                    params.requires_grad = True
                clnt_models[clnt] = train_model_avg(clnt_models[clnt], trn_x, trn_y,
                                                tst_x, tst_y,
                                                learning_rate * (lr_decay_per_round ** i), batch_size, epoch, print_per,
                                                weight_decay,
                                                data_obj.dataset, sch_step, sch_gamma)

                clnt_params_list[clnt] = get_mdl_params([clnt_models[clnt]], n_par)[0]

            # Scale with weights
            avg_model = set_client_from_params(model_func(), np.sum(clnt_params_list[selected_clnts]*weight_list[selected_clnts]/np.sum(weight_list[selected_clnts]), axis = 0))
            current_global_param = get_mdl_params([avg_model], n_par)[0]

            ###
            # Calculate communication cost and elapsed time (after training, before evaluation)
            num_clients = len(selected_clnts)
            model_transfers = num_clients * 2  # FedAvg: upload + download = 2x
            total_model_transfers += model_transfers
            cumulative_time = time.time() - training_start_time

            loss_tst, acc_tst = get_acc_loss(data_obj.tst_x, data_obj.tst_y,
                                             avg_model, data_obj.dataset, 0)
            tst_perf_sel[i] = [loss_tst, acc_tst, total_model_transfers, cumulative_time]

            print("**** Round %3d, Acc: %.4f, Loss: %.4f, Transfers: %d model-sizes, Time: %.2f s"
                  %(i+1, acc_tst, loss_tst, total_model_transfers, cumulative_time))



            writer.add_scalar('Loss-test/Sel_clients', tst_perf_sel[i][0]
                   , i
                  )

            writer.add_scalar('Accuracy-test/Sel_clients', tst_perf_sel[i][1]
                   , i
                  )

            prev_global_dual = update_residual_metrics(residual_metrics, i, clnt_params_list, selected_clnts,
                                                       current_global_param, prev_global_param, prev_global_dual)
            log_residual_scalars(writer, 'Sel_clients', residual_metrics[i], i)
            prev_global_param = current_global_param.copy()

            # Freeze model
            for params in avg_model.parameters():
                params.requires_grad = False
            if (not trial) and ((i+1) % save_period == 0):
                torch.save(avg_model.state_dict(), '%sModel/%s/%s/%dcom_sel.pt'
                               %(data_path, data_obj.name, suffix, (i+1)))

                np.save('%sModel/%s/%s/%dcom_tst_perf_sel.npy' %(data_path, data_obj.name, suffix, (i+1)), tst_perf_sel[:i+1])

                np.save('%sModel/%s/%s/%d_clnt_params_list.npy' %(data_path, data_obj.name, suffix, (i+1)), clnt_params_list)

                if (i+1) > save_period:
                    if os.path.exists('%sModel/%s/%s/%dcom_tst_perf_sel.npy' %(data_path, data_obj.name, suffix, i+1-save_period)):
                        # Delete the previous saved arrays
                        os.remove('%sModel/%s/%s/%dcom_tst_perf_sel.npy' %(data_path, data_obj.name, suffix, i+1-save_period))

                        os.remove('%sModel/%s/%s/%d_clnt_params_list.npy' %(data_path, data_obj.name, suffix, i+1-save_period))

            if ((i+1) % save_period == 0):
                fed_mdls_sel[i//save_period] = avg_model

    save_last_window_stats('FedAvg', tst_perf_sel[:, 0], tst_perf_sel[:, 1], output_dir=log_dir)
    register_method_performance('FedAvg', tst_perf_sel[:, 0], tst_perf_sel[:, 1], residual_metrics)

    return fed_mdls_sel, tst_perf_sel



def train_model_avg(model, trn_x, trn_y, tst_x, tst_y, learning_rate, batch_size, epoch, print_per, weight_decay,
                    dataset_name, sch_step=1, sch_gamma=1):
    n_trn = trn_x.shape[0]
    # Use multiple workers and pin_memory for faster data loading
    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name),
                              batch_size=batch_size,
                              shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate,  weight_decay=weight_decay)

    model.train();
    model = model.to(device)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch_step, gamma=sch_gamma)

    # Put tst_x=False if no tst data given
    print_test = not isinstance(tst_x, bool)

    loss_trn, acc_trn = get_acc_loss(trn_x, trn_y, model, dataset_name, weight_decay)
    if print_test:
        loss_tst, acc_tst = get_acc_loss(tst_x, tst_y, model, dataset_name, 0)
        print("Epoch %3d, Training Accuracy: %.4f, Loss: %.4f, Test Accuracy: %.4f, Loss: %.4f, LR: %.4f"
              % (0, acc_trn, loss_trn, acc_tst, loss_tst, scheduler.get_last_lr()[0]))
    else:
        print("Epoch %3d, Training Accuracy: %.4f, Loss: %.4f, LR: %.4f"
              % (0, acc_trn, loss_trn, scheduler.get_last_lr()[0]))

    model.train()

    for e in range(epoch):
        # Training

        trn_gen_iter = trn_gen.__iter__()
        for i in range(int(np.ceil(n_trn / batch_size))):
            batch_x, batch_y = trn_gen_iter.__next__()

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            y_pred = model(batch_x)
            loss = loss_fn(y_pred, batch_y.reshape(-1).long())

            loss = loss / list(batch_y.size())[0]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                           max_norm=max_norm)  # Clip gradients to prevent exploding
            optimizer.step()

        if (e + 1) % print_per == 0:
            loss_trn, acc_trn = get_acc_loss(trn_x, trn_y, model, dataset_name, weight_decay)
            if print_test:
                loss_tst, acc_tst = get_acc_loss(tst_x, tst_y, model, dataset_name, 0)
                print("Epoch %3d, Training Accuracy: %.4f, Loss: %.4f, Test Accuracy: %.4f, Loss: %.4f, LR: %.4f"
                      % (e + 1, acc_trn, loss_trn, acc_tst, loss_tst, scheduler.get_last_lr()[0]))
            else:
                print("Epoch %3d, Training Accuracy: %.4f, Loss: %.4f, LR: %.4f" % (
                    e + 1, acc_trn, loss_trn, scheduler.get_last_lr()[0]))

            model.train()
        scheduler.step()

    # Freeze model
    for params in model.parameters():
        params.requires_grad = False
    model.eval()

    return model
