import numpy as np
import time

from optimizer.ESAM import ESAM
from utils_libs import *
from utils_general import *
from Model.utils_models import *
from tensorboardX import SummaryWriter
from collections import Counter


# =============================================================================
# Plug-and-Play Dual Compensation Module
# =============================================================================

class DualCompensationModule:
    """
    即插即用的对偶补偿模块 (Plug-and-Play Dual Compensation Module)

    核心思想：为未被选中的客户端累积补偿系数，当客户端被选中时，
    使用累积的补偿系数来调整历史梯度更新。

    Reference: FedCVC (Federated Learning with Controlled Variable Classes)

    Args:
        n_client: 客户端总数
        act_prob: 客户端参与概率
        beta: 补偿系数控制参数
    """

    def __init__(self, n_client, act_prob, beta):
        self.n_client = n_client
        self.act_prob = act_prob
        self.beta = beta
        # 每个客户端的对偶步数（未被选中的轮数累积）
        self.dual_steps = np.ones(n_client, dtype=np.int32)

    def update_unselected_clients(self, unselected_clients):
        """
        更新未被选中客户端的对偶步数

        Args:
            unselected_clients: 未被选中的客户端索引列表
        """
        self.dual_steps[unselected_clients] += 1

    def get_compensation_coefficient(self, client_idx):
        """
        获取指定客户端的补偿系数

        Args:
            client_idx: 客户端索引

        Returns:
            compensation_coeff: 补偿系数 (1 + beta * dual_steps 或 1 + beta / act_prob)
        """
        if self.dual_steps[client_idx] <= (1 / self.act_prob):
            return 1 + self.beta * self.dual_steps[client_idx]
        else:
            return 1 + self.beta / self.act_prob

    def update_client_gradient(self, client_idx, curr_model_par, global_model_par, hist_params_diffs):
        """
        使用对偶补偿机制更新客户端的历史梯度

        Args:
            client_idx: 客户端索引
            curr_model_par: 客户端当前模型参数
            global_model_par: 全局模型参数
            hist_params_diffs: 历史参数差异（会被原地修改）

        Returns:
            hist_params_diffs: 更新后的历史参数差异
        """
        comp_coeff = self.get_compensation_coefficient(client_idx)
        delta = curr_model_par - global_model_par

        hist_params_diffs[client_idx] += comp_coeff * delta

        # 更新对偶步数
        if self.dual_steps[client_idx] <= (1 / self.act_prob):
            self.dual_steps[client_idx] = 1
        else:
            self.dual_steps[client_idx] -= int(1 / self.act_prob)

        return hist_params_diffs

    def get_state(self):
        """获取模块当前状态"""
        return {
            'dual_steps': self.dual_steps.copy(),
            'act_prob': self.act_prob,
            'beta': self.beta
        }

    def set_state(self, state):
        """从状态字典恢复模块状态"""
        self.dual_steps = state['dual_steps'].copy()
        self.act_prob = state['act_prob']
        self.beta = state['beta']

    def save_state(self, filepath):
        """保存模块状态到文件"""
        np.save(filepath, self.get_state())

    def load_state(self, filepath):
        """从文件加载模块状态"""
        state = np.load(filepath, allow_pickle=True).item()
        self.set_state(state)


def train_FedCVC_SGD(data_obj, act_prob,
                 learning_rate, batch_size, epoch, beta,com_amount, print_per,
                 weight_decay, model_func, init_model, alpha_coef,rho,
                 sch_step, sch_gamma, save_period,
                 suffix='', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1):
    suffix = 'FedCVC_SGD_' + suffix
    suffix += '_a%f_b%f_S%d_F%f_Lr%f_%d_%f_B%d_E%d_W%f' % (
    alpha_coef,beta, save_period, act_prob, learning_rate, sch_step, sch_gamma, batch_size, epoch, weight_decay)
    suffix += '_seed%d' % rand_seed
    suffix += '_lrdecay%f' % lr_decay_per_round

    n_client = data_obj.n_client
    clnt_x = data_obj.clnt_x;
    clnt_y = data_obj.clnt_y




    dual_steps = np.asarray([1 for _ in range(n_client)])

    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list / np.sum(weight_list) * n_client
    if (not trial) and (not os.path.exists('%sModel/%s/%s' % (data_path, data_obj.name, suffix))):
        os.mkdir('%sModel/%s/%s' % (data_path, data_obj.name, suffix))

    n_save_instances = int(com_amount / save_period)
    avg_cld_mdls = list(range(n_save_instances))  # Cloud models

    tst_cur_cld_perf = np.zeros((com_amount, 4))
    residual_metrics = np.zeros((com_amount, 4))

    n_par = len(get_mdl_params([model_func()])[0])

    hist_params_diffs = np.zeros((n_client, n_par)).astype('float32')
    init_par_list = get_mdl_params([init_model], n_par)[0]
    clnt_params_list = np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)  # n_client X n_par
    clnt_models = list(range(n_client))
    saved_itr = -1

    # writer object is for tensorboard visualization, comment out if not needed
    writer = SummaryWriter('%sRuns_FedCVC_SGD/%s/%s' % (data_path, data_obj.name, suffix[:]))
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
            print(f"current dual step list is {dual_steps}")
            while (True):
                np.random.seed(i + rand_seed + inc_seed)
                act_list = np.random.uniform(size=n_client)
                act_clients = act_list <= act_prob
                selected_clnts = np.sort(np.where(act_clients)[0])
                unselected_clnts = np.sort(np.where(act_clients == False)[0])
                dual_steps[unselected_clnts] += 1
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
                clnt_models[clnt] = train_model_FedCVC_SGD(model, model_func, alpha_coef_adpt,
                                                       cld_mdl_param_tensor, hist_params_diffs_curr,
                                                       trn_x, trn_y, learning_rate * (lr_decay_per_round ** i),
                                                       batch_size, epoch, print_per, weight_decay,
                                                       data_obj.dataset, sch_step, sch_gamma)
        
                curr_model_par = get_mdl_params([clnt_models[clnt]], n_par)[0]
                # No need to scale up hist terms. They are -\nabla/alpha and alpha is already scaled.
                print(f'before step is {dual_steps[clnt]}')
                if dual_steps[clnt] <= (1 / act_prob):
                    hist_params_diffs[clnt] += (1 + beta * dual_steps[clnt]) * (curr_model_par - cld_mdl_param)
                    dual_steps[clnt] = 1
                else:
                    hist_params_diffs[clnt] += (1 + 1 / act_prob * beta) * (curr_model_par - cld_mdl_param)
                    dual_steps[clnt] -= (1 / act_prob)
                clnt_params_list[clnt] = curr_model_par
                print(f'after step is {dual_steps[clnt]}')
            avg_mdl_param_sel = np.mean(clnt_params_list[selected_clnts], axis=0)

            cld_mdl_param = avg_mdl_param_sel + np.mean(hist_params_diffs, axis=0)

            cur_cld_model = set_client_from_params(model_func().to(device), cld_mdl_param)

            # Update all clients to the new global model for next round
            for clnt_idx in range(n_client):
                clnt_params_list[clnt_idx] = cld_mdl_param.copy()


            #####

            # Calculate communication cost and elapsed time
            num_clients = len(selected_clnts)
            model_transfers = num_clients * 2  # FedCVC: upload + download = 2x
            total_model_transfers += model_transfers
            cumulative_time = time.time() - training_start_time

            loss_tst, acc_tst = get_acc_loss(data_obj.tst_x, data_obj.tst_y,
                                             cur_cld_model, data_obj.dataset, 0)
            print("**** Round %3d, Acc: %.4f, Loss: %.4f, Transfers: %d model-sizes, Time: %.2f s"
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


    save_last_window_stats(suffix, tst_cur_cld_perf[:, 0], tst_cur_cld_perf[:, 1], output_dir=log_dir)
    register_method_performance(suffix, tst_cur_cld_perf[:, 0], tst_cur_cld_perf[:, 1], residual_metrics)

    return avg_cld_mdls,  tst_cur_cld_perf


def train_FedCVC(data_obj, act_prob,
                 learning_rate, batch_size, epoch, beta,com_amount, print_per,
                 weight_decay, model_func, init_model, alpha_coef,rho,
                 sch_step, sch_gamma, save_period,
                 suffix='', trial=True, data_path='', rand_seed=0, lr_decay_per_round=1):
    suffix = 'FedCVC_' + suffix
    suffix += '_a%f_b%f_S%d_F%f_Lr%f_%d_%f_B%d_E%d_W%f' % (
    alpha_coef, beta, save_period, act_prob, learning_rate, sch_step, sch_gamma, batch_size, epoch, weight_decay)
    suffix += '_seed%d' % rand_seed
    suffix += '_lrdecay%f' % lr_decay_per_round

    n_client = data_obj.n_client
    clnt_x = data_obj.clnt_x;
    clnt_y = data_obj.clnt_y




    dual_steps = np.asarray([1 for _ in range(n_client)])

    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list / np.sum(weight_list) * n_client
    if (not trial) and (not os.path.exists('%sModel/%s/%s' % (data_path, data_obj.name, suffix))):
        os.mkdir('%sModel/%s/%s' % (data_path, data_obj.name, suffix))

    n_save_instances = int(com_amount / save_period)
    avg_cld_mdls = list(range(n_save_instances))  # Cloud models

    tst_cur_cld_perf = np.zeros((com_amount, 4))  # [loss, acc, comm_cost (model × count), elapsed_time]

    n_par = len(get_mdl_params([model_func()])[0])

    hist_params_diffs = np.zeros((n_client, n_par)).astype('float32')
    init_par_list = get_mdl_params([init_model], n_par)[0]
    clnt_params_list = np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)  # n_client X n_par
    clnt_models = list(range(n_client))
    saved_itr = -1

    # writer object is for tensorboard visualization, comment out if not needed
    writer = SummaryWriter('%sRuns_FedCVC/%s/%s' % (data_path, data_obj.name, suffix[:]))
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

        # Initialize communication and time tracking
        training_start_time = time.time()
        total_model_transfers = 0  # Track number of model-size transfers

        for i in range(saved_itr + 1, com_amount):
            # Train if doesn't exist
            ### Fix randomness
            inc_seed = 0
            print(f"current dual step list is {dual_steps}")
            while (True):
                np.random.seed(i + rand_seed + inc_seed)
                act_list = np.random.uniform(size=n_client)
                act_clients = act_list <= act_prob
                selected_clnts = np.sort(np.where(act_clients)[0])
                unselected_clnts = np.sort(np.where(act_clients == False)[0])
                dual_steps[unselected_clnts] += 1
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
                clnt_models[clnt] = train_model_FedCVC(model, model_func, alpha_coef_adpt,
                                                       cld_mdl_param_tensor, hist_params_diffs_curr,
                                                       trn_x, trn_y, learning_rate * (lr_decay_per_round ** i),
                                                       batch_size, epoch, print_per, weight_decay,
                                                       data_obj.dataset, sch_step, sch_gamma)
        
                curr_model_par = get_mdl_params([clnt_models[clnt]], n_par)[0]
                # No need to scale up hist terms. They are -\nabla/alpha and alpha is already scaled.
                print(f'before step is {dual_steps[clnt]}')
                if dual_steps[clnt] <= (1 / act_prob):
                    hist_params_diffs[clnt] += (1 + beta * dual_steps[clnt]) * (curr_model_par - cld_mdl_param)
                    dual_steps[clnt] = 1
                else:
                    hist_params_diffs[clnt] += (1 + 1 / act_prob * beta) * (curr_model_par - cld_mdl_param)
                    dual_steps[clnt] -= (1 / act_prob)
                clnt_params_list[clnt] = curr_model_par
                print(f'after step is {dual_steps[clnt]}')
            avg_mdl_param_sel = np.mean(clnt_params_list[selected_clnts], axis=0)

            cld_mdl_param = avg_mdl_param_sel + np.mean(hist_params_diffs, axis=0)

            cur_cld_model = set_client_from_params(model_func().to(device), cld_mdl_param)


            # Calculate communication cost and elapsed time
            num_clients = len(selected_clnts)
            model_transfers = num_clients * 2  # FedCVC: upload + download = 2x
            total_model_transfers += model_transfers
            cumulative_time = time.time() - training_start_time

            loss_tst, acc_tst = get_acc_loss(data_obj.tst_x, data_obj.tst_y,
                                             cur_cld_model, data_obj.dataset, 0)
            print("**** Round %3d, Acc: %.4f, Loss: %.4f, Transfers: %d model-sizes, Time: %.2f s"
                  % (i + 1, acc_tst, loss_tst, total_model_transfers, cumulative_time))
            tst_cur_cld_perf[i] = [loss_tst, acc_tst, total_model_transfers, cumulative_time]

            writer.add_scalar('Loss-test/Current_cloud', tst_cur_cld_perf[i][0], i)
            writer.add_scalar('Accuracy-test/Current_cloud', tst_cur_cld_perf[i][1], i)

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


    return avg_cld_mdls,  tst_cur_cld_perf




def train_model_FedCVC(model, model_func, alpha, global_model_param, parameter_drifts_curr,
                            trn_x, trn_y,
                            learning_rate, batch_size, epoch, print_per,
                            weight_decay, dataset_name, sch_step, sch_gamma):
    n_trn = trn_x.shape[0]
    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name), batch_size=batch_size,
                              shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='mean')

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    rho_optimizer = ESAM(model.parameters(), optimizer, rho=0.1)

    # model.train()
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
            rho_optimizer.step()

            local_parameter = None
            for param in model.parameters():
                if not isinstance(local_parameter, torch.Tensor):
                    # Initially nothing to concatenate
                    local_parameter = param.reshape(-1)
                else:
                    local_parameter = torch.cat((local_parameter, param.reshape(-1)), 0)

            loss_cp = alpha / 2 * torch.sum(
                (local_parameter - (global_model_param - parameter_drifts_curr)) * (
                        local_parameter - (global_model_param - parameter_drifts_curr)))

            loss_correct = loss_cp
            loss_correct.backward()

            torch.nn.utils.clip_grad_norm_(parameters=model.parameters(),
                                           max_norm=max_norm)  # Clip gradients to prevent exploding
            optimizer.step()
            # epoch_loss += loss.item() * list(batch_y.size())[0]

        if (e + 1) % print_per == 0:
            epoch_loss /= n_trn
            if weight_decay != None:
                # Add L2 loss to complete f_i
                params = get_mdl_params([model], n_par)
                epoch_loss += (weight_decay) / 2 * np.sum(params * params)

            print("Epoch %3d, Training Loss: %.4f, LR: %.5f"
                  % (e + 1, epoch_loss, scheduler.get_last_lr()[0]))

            # model.train()
        scheduler.step()

    # Freeze model
    for params in model.parameters():
        params.requires_grad = False
    model.eval()

    return model



def train_model_FedCVC_SGD(model, model_func, alpha, global_model_param, hist_i,
                      trn_x, trn_y,
                      learning_rate, batch_size, epoch, print_per,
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

            loss = loss_f_i + loss_cp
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
