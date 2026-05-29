import numpy as np
import time
from utils_libs import *
from utils_general import *
from Model.utils_models import *
from tensorboardX import SummaryWriter
from .utils_methods_FedPM import _copy_state_dict_to_cpu


def train_FedKPM_C(data_obj, act_prob, learning_rate, batch_size, epoch,
                   com_amount, print_per, weight_decay,
                   model_func, init_model, sch_step, sch_gamma,
                   save_period, suffix='', trial=True, data_path='', rand_seed=0,
                   lr_decay_per_round=1, fedkpm_mixing_damping=0.01,
                   fedkpm_precondition_damping=1.0, fedkpm_cov_batch_size=-1,
                   fedkpm_precondition_local_grad=False, fedkpm_precondition_use_output_factor=False,
                   fedkpm_compute_on_whole_data=True,
                   fedkpm_reset_factors=True, fedkpm_factor_compute_frequency=1,
                   fedkpm_precondition_skip_first_round=False,
                   fedkpm_layer_policy='all',
                   fedkpm_factor_rank=-1, fedkpm_factor_normalize=True,
                   fedkpm_output_factor_strength=0.45,
                   fedkpm_local_precondition_strength=0.35,
                   fedkpm_server_blend=1.0, fedkpm_inv_eig_cap=100.0,
                   fedkpm_use_output_factor=True,
                   fedkpm_residual_correction=True,
                   fedkpm_residual_strength=0.5,
                   fedkpm_residual_clip=1.0,
                   fedkpm_min_residual_gate=0.0,
                   fedkpm_output_reliability_power=1.0,
                   fedkpm_min_output_reliability=0.08,
                   fedkpm_output_warmup_rounds=5,
                   fedkpm_method_name='FedKPM_C'):
    """
    FedKPM-C 参数说明：
        fedkpm_mixing_damping：服务器端聚合时给 A/G 因子加的阻尼项，用于提高矩阵求逆稳定性。
        fedkpm_precondition_damping：客户端本地预条件时给 A/G 因子加的阻尼项。
        fedkpm_cov_batch_size：估计 A/G 时使用的本地样本数；-1 表示使用客户端全部本地数据。
        fedkpm_precondition_local_grad：是否在客户端本地训练时用 A 对梯度做预条件；默认关闭，让主要创新集中在服务器聚合端。
        fedkpm_precondition_use_output_factor：本地预条件是否使用输出侧 G；默认 False 表示本地只用 A，服务器聚合仍可用 A+G。
        fedkpm_compute_on_whole_data：是否从本地数据中单独估计因子；当前实现建议保持 True。
        fedkpm_reset_factors：每轮是否丢弃缓存的 A/G 因子并重新计算。
        fedkpm_factor_compute_frequency：启用因子缓存时，每隔多少轮重新计算一次 A/G。
        fedkpm_precondition_skip_first_round：是否跳过第一次因子构建阶段的本地预条件。
        fedkpm_layer_policy：计算 A/G 的层范围；FedKPM-C 默认 all，轻量版 FedKPM 默认 late。
        fedkpm_factor_rank：A/G 因子的低秩近似阶数；-1 表示保留完整矩阵。
        fedkpm_factor_normalize：是否在阻尼和聚合前对因子按迹归一化。
        fedkpm_output_factor_strength：输出侧 G 的使用强度；1.0 表示完整使用 G，0.0 表示退化为只用 A。
        fedkpm_local_precondition_strength：本地预条件梯度与原始梯度的混合强度。
        fedkpm_server_blend：服务器端 KPM 聚合与 FedAvg 聚合的混合强度；1.0 表示完全使用 KPM 聚合。
        fedkpm_inv_eig_cap：因子求逆时允许的最大逆特征值；<=0 表示不截断。
        fedkpm_use_output_factor：是否计算并使用输出侧 G 因子。
        fedkpm_residual_correction：是否启用 FedAvg 锚定的 KPM 残差修正。
        fedkpm_residual_strength：KPM 残差修正的最大强度，越大越依赖二阶修正。
        fedkpm_residual_clip：KPM 残差相对 FedAvg 更新范数的裁剪倍数，防止曲率残差过大。
        fedkpm_min_residual_gate：可信度门控的最小下界；默认 0 表示方向冲突时不强行使用残差。
        fedkpm_output_reliability_power：可选的 G 可靠性收缩强度；0 表示关闭该收缩。
        fedkpm_min_output_reliability：G 可靠性的最小下界；1 表示不做可靠性收缩。
        fedkpm_output_warmup_rounds：G 强度预热轮数；0 表示从第一轮开始完整使用 G。
        fedkpm_method_name：保存日志和模型时使用的方法名；FedKPM_C 为全层版，FedKPM 为轻量版。
    """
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
    suffix = generate_valid_suffix(fedkpm_method_name, base_params) + suffix

    n_client = data_obj.n_client
    clnt_x = data_obj.clnt_x
    clnt_y = data_obj.clnt_y

    weight_list = np.asarray([len(clnt_y[i]) for i in range(n_client)])
    weight_list = weight_list.reshape((n_client, 1))

    model_dir = os.path.normpath(os.path.join(data_path, 'Model', data_obj.name, suffix))
    os.makedirs(model_dir, exist_ok=True)

    n_save_instances = int(com_amount / save_period)
    fed_mdls_sel = list(range(n_save_instances))

    tst_perf_sel = np.zeros((com_amount, 4))
    residual_metrics = np.zeros((com_amount, 4))
    n_par = len(get_mdl_params([model_func()])[0])

    init_par_list = get_mdl_params([init_model], n_par)[0]
    clnt_params_list = np.ones(n_client).astype('float32').reshape(-1, 1) * init_par_list.reshape(1, -1)

    saved_itr = -1
    writer, log_dir = _create_fedkpm_summary_writer(fedkpm_method_name, data_path, data_obj.name, suffix, trial)

    if not trial:
        for i in range(com_amount):
            model_path = os.path.join(model_dir, f'{i + 1}com_sel.pt')
            perf_path = os.path.join(model_dir, f'{i + 1}com_tst_perf_sel.npy')
            params_path = os.path.join(model_dir, f'{i + 1}_clnt_params_list.npy')
            if os.path.exists(model_path):
                saved_itr = i

                fed_model = model_func()
                fed_model.load_state_dict(torch.load(model_path, map_location=device))
                fed_model.eval()
                fed_model = fed_model.to(device)
                for params in fed_model.parameters():
                    params.requires_grad = False

                fed_mdls_sel[saved_itr // save_period] = fed_model

                if os.path.exists(perf_path):
                    loaded_perf = np.load(perf_path)
                    if loaded_perf.shape[1] == 2:
                        tst_perf_sel[:i + 1, :2] = loaded_perf
                        tst_perf_sel[:i + 1, 2:] = 0
                    else:
                        tst_perf_sel[:i + 1] = loaded_perf
                    clnt_params_list = np.load(params_path)

    final_model_path = os.path.join(model_dir, f'{com_amount}com_sel.pt')
    if (trial) or (not os.path.exists(final_model_path)):
        clnt_models = list(range(n_client))
        if saved_itr == -1:
            avg_model = model_func().to(device)
            avg_model.load_state_dict(copy.deepcopy(init_model.state_dict()), strict=False)
        else:
            avg_model = model_func().to(device)
            recent_model_path = os.path.join(model_dir, f'{saved_itr + 1}com_sel.pt')
            avg_model.load_state_dict(torch.load(recent_model_path, map_location=device))

        prev_global_param = get_mdl_params([avg_model], n_par)[0]
        prev_global_dual = np.zeros_like(prev_global_param)

        training_start_time = time.time()
        total_model_transfers = 0
        client_factor_cache = [dict() for _ in range(n_client)]

        for i in range(saved_itr + 1, com_amount):
            inc_seed = 0
            while True:
                np.random.seed(i + rand_seed + inc_seed)
                act_list = np.random.uniform(size=n_client)
                act_clients = act_list <= act_prob
                selected_clnts = np.sort(np.where(act_clients)[0])
                inc_seed += 1
                if len(selected_clnts) != 0:
                    break

            print('Selected Clients: %s' % (', '.join(['%2d' % item for item in selected_clnts])))
            round_output_strength = _scheduled_output_strength(
                fedkpm_output_factor_strength, i, fedkpm_output_warmup_rounds,
                fedkpm_min_output_reliability
            )

            del clnt_models
            clnt_models = list(range(n_client))
            local_state_dicts = []
            local_factors = []

            for clnt in selected_clnts:
                print('---- Training client %d' % clnt)
                trn_x = clnt_x[clnt]
                trn_y = clnt_y[clnt]
                tst_x = False
                tst_y = False

                clnt_models[clnt] = model_func().to(device)
                clnt_models[clnt].load_state_dict(copy.deepcopy(avg_model.state_dict()), strict=False)

                for params in clnt_models[clnt].parameters():
                    params.requires_grad = True

                clnt_models[clnt], client_factor_cache[clnt] = train_model_FedKPM_C(
                    clnt_models[clnt], trn_x, trn_y, tst_x, tst_y,
                    learning_rate * (lr_decay_per_round ** i), batch_size, epoch, print_per,
                    weight_decay, data_obj.dataset, sch_step, sch_gamma,
                    client_factors=client_factor_cache[clnt],
                    round_number=i,
                    fedkpm_precondition_local_grad=fedkpm_precondition_local_grad,
                    fedkpm_precondition_damping=fedkpm_precondition_damping,
                    fedkpm_cov_batch_size=fedkpm_cov_batch_size,
                    fedkpm_compute_on_whole_data=fedkpm_compute_on_whole_data,
                    fedkpm_reset_factors=fedkpm_reset_factors,
                    fedkpm_factor_compute_frequency=fedkpm_factor_compute_frequency,
                    fedkpm_precondition_skip_first_round=fedkpm_precondition_skip_first_round,
                    fedkpm_precondition_use_output_factor=fedkpm_precondition_use_output_factor,
                    fedkpm_layer_policy=fedkpm_layer_policy,
                    fedkpm_factor_rank=fedkpm_factor_rank,
                    fedkpm_factor_normalize=fedkpm_factor_normalize,
                    fedkpm_output_factor_strength=round_output_strength,
                    fedkpm_local_precondition_strength=fedkpm_local_precondition_strength,
                    fedkpm_inv_eig_cap=fedkpm_inv_eig_cap,
                    fedkpm_use_output_factor=fedkpm_use_output_factor,
                    fedkpm_output_reliability_power=fedkpm_output_reliability_power,
                    fedkpm_min_output_reliability=fedkpm_min_output_reliability
                )

                local_factors.append(client_factor_cache[clnt])
                local_state_dicts.append(_copy_state_dict_to_cpu(clnt_models[clnt].state_dict()))
                clnt_params_list[clnt] = get_mdl_params([clnt_models[clnt]], n_par)[0]

            selected_weights = weight_list[selected_clnts].reshape(-1).astype(np.float64)
            selected_weights = selected_weights / np.sum(selected_weights)

            avg_model = fedkpm_c_aggregate(
                model_func, local_state_dicts, local_factors, selected_weights,
                global_state_dict=_copy_state_dict_to_cpu(avg_model.state_dict()),
                fedkpm_mixing_damping=fedkpm_mixing_damping,
                fedkpm_factor_normalize=fedkpm_factor_normalize,
                fedkpm_output_factor_strength=round_output_strength,
                fedkpm_server_blend=fedkpm_server_blend,
                fedkpm_inv_eig_cap=fedkpm_inv_eig_cap,
                fedkpm_residual_correction=fedkpm_residual_correction,
                fedkpm_residual_strength=fedkpm_residual_strength,
                fedkpm_residual_clip=fedkpm_residual_clip,
                fedkpm_min_residual_gate=fedkpm_min_residual_gate,
                fedkpm_output_reliability_power=fedkpm_output_reliability_power,
                fedkpm_min_output_reliability=fedkpm_min_output_reliability
            )
            current_global_param = get_mdl_params([avg_model], n_par)[0]

            num_clients = len(selected_clnts)
            factor_transfers = _estimate_fedkpm_factor_transfers(
                local_factors, n_par, fedkpm_factor_rank
            )
            model_transfers = num_clients * 2 + factor_transfers
            total_model_transfers += model_transfers
            cumulative_time = time.time() - training_start_time

            loss_tst, acc_tst = get_acc_loss(data_obj.tst_x, data_obj.tst_y,
                                             avg_model, data_obj.dataset, 0)
            tst_perf_sel[i] = [loss_tst, acc_tst, total_model_transfers, cumulative_time]

            print("**** Round %3d, Acc: %.4f, Loss: %.4f, Transfers: %.4f model-sizes, Time: %.2f s"
                  % (i + 1, acc_tst, loss_tst, total_model_transfers, cumulative_time))

            writer.add_scalar('Loss-test/Sel_clients', tst_perf_sel[i][0], i)
            writer.add_scalar('Accuracy-test/Sel_clients', tst_perf_sel[i][1], i)

            prev_global_dual = update_residual_metrics(residual_metrics, i, clnt_params_list, selected_clnts,
                                                       current_global_param, prev_global_param, prev_global_dual)
            log_residual_scalars(writer, 'Sel_clients', residual_metrics[i], i)
            prev_global_param = current_global_param.copy()

            for params in avg_model.parameters():
                params.requires_grad = False

            if (not trial) and ((i + 1) % save_period == 0):
                model_path = os.path.join(model_dir, f'{i + 1}com_sel.pt')
                perf_path = os.path.join(model_dir, f'{i + 1}com_tst_perf_sel.npy')
                params_path = os.path.join(model_dir, f'{i + 1}_clnt_params_list.npy')
                torch.save(avg_model.state_dict(), model_path)
                np.save(perf_path, tst_perf_sel[:i + 1])
                np.save(params_path, clnt_params_list)

                if (i + 1) > save_period:
                    prev_perf_path = os.path.join(model_dir, f'{i + 1 - save_period}com_tst_perf_sel.npy')
                    prev_params_path = os.path.join(model_dir, f'{i + 1 - save_period}_clnt_params_list.npy')
                    if os.path.exists(prev_perf_path):
                        os.remove(prev_perf_path)
                    if os.path.exists(prev_params_path):
                        os.remove(prev_params_path)

            if ((i + 1) % save_period == 0):
                fed_mdls_sel[i // save_period] = avg_model

    save_last_window_stats(fedkpm_method_name, tst_perf_sel[:, 0], tst_perf_sel[:, 1], output_dir=log_dir)
    register_method_performance(fedkpm_method_name, tst_perf_sel[:, 0], tst_perf_sel[:, 1], residual_metrics)
    writer.close()

    return fed_mdls_sel, tst_perf_sel


def train_model_FedKPM_C(model, trn_x, trn_y, tst_x, tst_y, learning_rate, batch_size, epoch, print_per,
                         weight_decay, dataset_name, sch_step=1, sch_gamma=1,
                         client_factors=None, round_number=None, fedkpm_precondition_local_grad=True,
                         fedkpm_precondition_damping=1.0, fedkpm_cov_batch_size=-1,
                          fedkpm_compute_on_whole_data=True, fedkpm_reset_factors=True,
                          fedkpm_factor_compute_frequency=1, fedkpm_precondition_skip_first_round=False,
                          fedkpm_precondition_use_output_factor=False,
                          fedkpm_layer_policy='all', fedkpm_factor_rank=-1,
                          fedkpm_factor_normalize=True, fedkpm_output_factor_strength=0.45,
                         fedkpm_local_precondition_strength=0.35, fedkpm_inv_eig_cap=-1.0,
                         fedkpm_use_output_factor=True,
                         fedkpm_output_reliability_power=1.0,
                         fedkpm_min_output_reliability=0.08):
    if not fedkpm_compute_on_whole_data:
        raise NotImplementedError('FedKPM-C currently follows the whole-data factor path.')

    n_trn = trn_x.shape[0]
    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name),
                              batch_size=batch_size,
                              shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    model.train()
    model = model.to(device)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch_step, gamma=sch_gamma)

    print_test = not isinstance(tst_x, bool)
    loss_trn, acc_trn = get_acc_loss(trn_x, trn_y, model, dataset_name, weight_decay)
    if print_test:
        loss_tst, acc_tst = get_acc_loss(tst_x, tst_y, model, dataset_name, 0)
        print("Epoch %3d, Training Accuracy: %.4f, Loss: %.4f, Test Accuracy: %.4f, Loss: %.4f, LR: %.4f"
              % (0, acc_trn, loss_trn, acc_tst, loss_tst, scheduler.get_last_lr()[0]))
    else:
        print("Epoch %3d, Training Accuracy: %.4f, Loss: %.4f, LR: %.4f"
              % (0, acc_trn, loss_trn, scheduler.get_last_lr()[0]))

    client_factors = copy.deepcopy(client_factors) if client_factors is not None else {}
    preconditioner = {}
    reset_factors = False
    if (fedkpm_precondition_local_grad and fedkpm_compute_on_whole_data and
            not fedkpm_precondition_skip_first_round):
        if len(client_factors) == 0:
            reset_factors = True
            client_factors = compute_fedkpm_c_factors(
                model, trn_x, trn_y, batch_size, dataset_name,
                cov_batch_size=fedkpm_cov_batch_size,
                layer_policy=fedkpm_layer_policy,
                factor_rank=fedkpm_factor_rank,
                use_output_factor=fedkpm_use_output_factor
            )
        preconditioner = _build_kfac_preconditioner(
            client_factors, fedkpm_precondition_damping,
            fedkpm_factor_normalize,
            fedkpm_output_factor_strength if fedkpm_precondition_use_output_factor else 0.0,
            fedkpm_inv_eig_cap, fedkpm_output_reliability_power,
            fedkpm_min_output_reliability
        )

    if fedkpm_reset_factors or reset_factors:
        client_factors = {}

    model.train()
    for e in range(epoch):
        trn_gen_iter = trn_gen.__iter__()
        for _ in range(int(np.ceil(n_trn / batch_size))):
            batch_x, batch_y = trn_gen_iter.__next__()

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            y_pred = model(batch_x)
            loss = loss_fn(y_pred, batch_y.reshape(-1).long())

            loss = loss / list(batch_y.size())[0]
            optimizer.zero_grad()
            loss.backward()
            if len(preconditioner) > 0:
                _apply_kfac_preconditioner(model, preconditioner, fedkpm_local_precondition_strength)
            torch.nn.utils.clip_grad_norm_(parameters=model.parameters(), max_norm=max_norm)
            optimizer.step()

        if (e + 1) % print_per == 0:
            loss_trn, acc_trn = get_acc_loss(trn_x, trn_y, model, dataset_name, weight_decay)
            if print_test:
                loss_tst, acc_tst = get_acc_loss(tst_x, tst_y, model, dataset_name, 0)
                print("Epoch %3d, Training Accuracy: %.4f, Loss: %.4f, Test Accuracy: %.4f, Loss: %.4f, LR: %.4f"
                      % (e + 1, acc_trn, loss_trn, acc_tst, loss_tst, scheduler.get_last_lr()[0]))
            else:
                print("Epoch %3d, Training Accuracy: %.4f, Loss: %.4f, LR: %.4f"
                      % (e + 1, acc_trn, loss_trn, scheduler.get_last_lr()[0]))

            model.train()
        scheduler.step()

    if fedkpm_compute_on_whole_data:
        should_compute = len(client_factors) == 0
        if round_number is not None and fedkpm_factor_compute_frequency is not None:
            if fedkpm_factor_compute_frequency <= 0:
                raise ValueError('fedkpm_factor_compute_frequency must be a positive integer or None.')
            should_compute = should_compute or ((round_number + 1) % fedkpm_factor_compute_frequency) == 0
        if should_compute:
            client_factors = compute_fedkpm_c_factors(
                model, trn_x, trn_y, batch_size, dataset_name,
                cov_batch_size=fedkpm_cov_batch_size,
                layer_policy=fedkpm_layer_policy,
                factor_rank=fedkpm_factor_rank,
                use_output_factor=fedkpm_use_output_factor
            )

    for params in model.parameters():
        params.requires_grad = False
    model.eval()

    return model, client_factors


def compute_fedkpm_c_factors(model, trn_x, trn_y, batch_size, dataset_name,
                             cov_batch_size=-1, layer_policy='all', factor_rank=-1,
                             use_output_factor=True):
    a_sums = {}
    g_sums = {}
    a_counts = {}
    g_counts = {}
    conv_names = set()
    handles = []
    selected_names = _select_fedkpm_layer_names(model, layer_policy)

    def update_factor(store, counts, name, xtx, count):
        xtx = xtx.detach()
        if name not in store:
            store[name] = xtx
            counts[name] = count
        else:
            store[name] = store[name] + xtx
            counts[name] += count

    def update_linear_g(name, delta):
        delta = delta.detach()
        delta = delta.reshape(-1, delta.size(-1)).float()
        if delta.size(0) == 0:
            return
        xtx = torch.matmul(delta.transpose(0, 1), delta)
        update_factor(g_sums, g_counts, name, xtx, delta.size(0))

    def update_conv_g(name, delta):
        delta = delta.detach().float()
        if delta.size(0) == 0:
            return
        delta = delta.reshape(delta.size(0), delta.size(1), -1)
        out_size = delta.shape[-1]
        xtx = torch.bmm(delta, delta.transpose(1, 2)).sum(dim=0).div(out_size)
        update_factor(g_sums, g_counts, name, xtx, delta.size(0))

    def get_linear_forward_hook(name):
        def hook(module, input, output):
            x = input[0].detach()
            x = x.reshape(-1, x.size(-1)).float()
            if x.size(0) == 0:
                return
            xtx = torch.matmul(x.transpose(0, 1), x)
            update_factor(a_sums, a_counts, name, xtx, x.size(0))
            if use_output_factor and torch.is_tensor(output) and output.requires_grad:
                output.register_hook(lambda grad, hook_name=name: update_linear_g(hook_name, grad))
        return hook

    def get_conv_forward_hook(name):
        def hook(module, input, output):
            x = input[0].detach()
            if x.size(0) == 0:
                return
            x = x.float().permute(0, 2, 3, 1).reshape(-1, x.size(1))
            if x.size(0) == 0:
                return
            xtx = torch.matmul(x.transpose(0, 1), x)
            update_factor(a_sums, a_counts, name, xtx, x.size(0))
            if use_output_factor and torch.is_tensor(output) and output.requires_grad:
                output.register_hook(lambda grad, hook_name=name: update_conv_g(hook_name, grad))
        return hook

    for name, module in model.named_modules():
        if name not in selected_names:
            continue
        if isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_hook(get_linear_forward_hook(name)))
        elif isinstance(module, torch.nn.Conv2d):
            handles.append(module.register_forward_hook(get_conv_forward_hook(name)))
            conv_names.add(name)

    param_flags = [param.requires_grad for param in model.parameters()]
    for param in model.parameters():
        param.requires_grad = True

    was_training = model.training
    model.eval()

    factor_dataset = Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name)
    if cov_batch_size != -1:
        if cov_batch_size <= 0 or cov_batch_size > len(factor_dataset):
            raise ValueError('fedkpm_cov_batch_size must be -1 or in [1, len(train_dataset)].')
        subset_indices = torch.randperm(len(factor_dataset))[:cov_batch_size]
        factor_dataset = torch.utils.data.Subset(factor_dataset, subset_indices)

    factor_gen = data.DataLoader(factor_dataset, batch_size=batch_size, shuffle=False)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')

    if use_output_factor:
        for batch_x, batch_y in factor_gen:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            model.zero_grad(set_to_none=True)
            y_pred = model(batch_x)
            loss = loss_fn(y_pred, batch_y.reshape(-1).long())
            loss.backward()
    else:
        with torch.inference_mode():
            for batch_x, _ in factor_gen:
                batch_x = batch_x.to(device)
                model(batch_x)

    model.zero_grad(set_to_none=True)
    for handle in handles:
        handle.remove()

    model.train(was_training)
    for param, flag in zip(model.parameters(), param_flags):
        param.requires_grad = flag

    factors = {}
    for name in a_sums.keys():
        if use_output_factor and name not in g_sums:
            continue
        a_factor = a_sums[name] / max(a_counts[name], 1)
        factors[name] = {
            'A': _truncate_spd(a_factor, factor_rank).detach().cpu(),
            'is_conv': name in conv_names,
            'is_conv_channel_factor': name in conv_names
        }
        if use_output_factor:
            g_factor = g_sums[name] / max(g_counts[name], 1)
            factors[name]['G'] = _truncate_spd(g_factor, factor_rank).detach().cpu()
    factors['meta'] = {
        'class_counts': _compute_class_counts(trn_y, _infer_num_classes(model)),
        'num_classes': _infer_num_classes(model)
    }
    return factors


def fedkpm_c_aggregate(model_func, state_dicts, all_factors, weights,
                       global_state_dict=None,
                       fedkpm_mixing_damping=0.01,
                       fedkpm_factor_normalize=True,
                       fedkpm_output_factor_strength=0.45,
                       fedkpm_server_blend=1.0, fedkpm_inv_eig_cap=-1.0,
                       fedkpm_residual_correction=True,
                       fedkpm_residual_strength=0.5,
                       fedkpm_residual_clip=1.0,
                       fedkpm_min_residual_gate=0.0,
                       fedkpm_output_reliability_power=1.0,
                       fedkpm_min_output_reliability=0.08):
    aggregated_state = {}
    server_blend = _clamp01(fedkpm_server_blend)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / np.maximum(weights.sum(), 1e-12)

    for key in state_dicts[0].keys():
        h_avged = False
        if key.endswith('.weight'):
            module_name = key[:-len('.weight')]
            if _has_kfac_factors_for_all_clients(module_name, all_factors):
                kpm_weight = _fedkpm_c_weight_average(
                    key, module_name, state_dicts, all_factors, global_state_dict, weights,
                    fedkpm_mixing_damping, fedkpm_factor_normalize,
                    fedkpm_output_factor_strength, fedkpm_inv_eig_cap,
                    fedkpm_output_reliability_power,
                    fedkpm_min_output_reliability
                )
                if kpm_weight is not None:
                    fedavg_weight = _weighted_tensor_average(key, state_dicts, weights)
                    if fedkpm_residual_correction and global_state_dict is not None:
                        aggregated = _fedkpm_residual_anchor(
                            key, fedavg_weight, kpm_weight, global_state_dict,
                            fedkpm_residual_strength, fedkpm_residual_clip,
                            fedkpm_min_residual_gate
                        )
                    else:
                        aggregated = kpm_weight
                    if server_blend < 1.0:
                        aggregated = fedavg_weight * (1.0 - server_blend) + aggregated * server_blend
                    aggregated_state[key] = aggregated
                    h_avged = True

        if not h_avged:
            aggregated_state[key] = _weighted_tensor_average(key, state_dicts, weights)

    avg_model = model_func().to(device)
    avg_model.load_state_dict(aggregated_state, strict=False)
    avg_model.eval()
    for params in avg_model.parameters():
        params.requires_grad = False
    return avg_model


def _fedkpm_c_weight_average(key, module_name, state_dicts, all_factors, global_state_dict, weights,
                             damping, normalize_factors,
                             output_factor_strength, inv_eig_cap,
                             output_reliability_power, min_output_reliability):
    original_shape = state_dicts[0][key].shape
    first_param = state_dicts[0][key]
    out_dim = first_param.shape[0]
    global_param = global_state_dict[key].to(device).float().view(out_dim, -1)

    a_factors = []
    g_factors = []
    mixed_terms = []
    use_conv_channel_factor = False

    for idx, state_dict in enumerate(state_dicts):
        factors = all_factors[idx][module_name]
        A_raw = factors['A'].to(device).float()
        G_raw = factors.get('G', None)
        is_conv_channel_factor = _uses_conv_channel_factor(factors, first_param, A_raw)
        if is_conv_channel_factor:
            param = _conv_weight_to_channel_blocks(state_dict[key].to(device).float())
            global_matrix = _conv_weight_to_channel_blocks(global_state_dict[key].to(device).float())
            use_conv_channel_factor = True
        else:
            param = state_dict[key].to(device).float().view(out_dim, -1)
            global_matrix = global_param

        A = _prepare_kfac_factor(A_raw, damping, normalize_factors, strength=1.0)
        if G_raw is None or output_factor_strength <= 0.0:
            G = torch.eye(out_dim, dtype=A.dtype, device=device)
        else:
            G_raw = G_raw.to(device).float()
            rel = _output_factor_reliability(
                G_raw, all_factors[idx], out_dim,
                output_reliability_power, min_output_reliability
            )
            G = _prepare_output_factor(
                G_raw, damping, normalize_factors,
                output_factor_strength, rel
            )
        a_factors.append(A)
        g_factors.append(G)
        delta = param - global_matrix
        if is_conv_channel_factor:
            mixed_delta = torch.einsum('oi,ijk,jc->ock', G, delta, A)
        else:
            mixed_delta = torch.matmul(torch.matmul(G, delta), A)
        mixed_terms.append(mixed_delta * float(weights[idx]))

    A_bar = _spd_factor_mean(a_factors, weights)
    G_bar = _spd_factor_mean(g_factors, weights)
    A_bar_inv = _bounded_spd_inverse(A_bar, inv_eig_cap)
    G_bar_inv = _bounded_spd_inverse(G_bar, inv_eig_cap)
    mixed_sum = sum(mixed_terms)
    if use_conv_channel_factor:
        aggregated_delta = torch.einsum('oi,ijk,jc->ock', G_bar_inv, mixed_sum, A_bar_inv)
        aggregated = _channel_blocks_to_conv_weight(global_matrix + aggregated_delta, original_shape)
    else:
        aggregated_delta = torch.matmul(torch.matmul(G_bar_inv, mixed_sum), A_bar_inv)
        aggregated = global_param + aggregated_delta
    return aggregated.view(original_shape).detach()


def _fedkpm_residual_anchor(key, fedavg_weight, kpm_weight, global_state_dict,
                            residual_strength=0.5, residual_clip=1.0,
                            min_residual_gate=0.0):
    if not torch.is_floating_point(fedavg_weight):
        return fedavg_weight

    global_weight = global_state_dict[key].to(device).float()
    fedavg_weight = fedavg_weight.to(device).float()
    kpm_weight = kpm_weight.to(device).float()

    avg_delta = fedavg_weight - global_weight
    kpm_delta = kpm_weight - global_weight
    residual = kpm_delta - avg_delta

    avg_vec = avg_delta.reshape(-1)
    residual_vec = residual.reshape(-1)
    avg_norm = torch.linalg.vector_norm(avg_vec)
    residual_norm = torch.linalg.vector_norm(residual_vec)
    if avg_norm.item() <= 1e-12 or residual_norm.item() <= 1e-12:
        return fedavg_weight.detach()

    cos = torch.dot(avg_vec, residual_vec) / (avg_norm * residual_norm + 1e-12)
    direction_gate = torch.clamp((cos + 1.0) * 0.5, min=float(min_residual_gate), max=1.0)
    gate = _clamp01(residual_strength) * direction_gate

    max_residual_norm = max(float(residual_clip), 0.0) * avg_norm
    if max_residual_norm.item() > 0.0 and residual_norm.item() > max_residual_norm.item():
        residual = residual * (max_residual_norm / (residual_norm + 1e-12))

    return (fedavg_weight + residual * gate).detach()


def _scheduled_output_strength(base_strength, round_number, warmup_rounds, min_strength):
    base_strength = _clamp01(base_strength)
    min_strength = _clamp01(min_strength)
    warmup_rounds = int(warmup_rounds) if warmup_rounds is not None else 0
    if warmup_rounds <= 0:
        return base_strength
    progress = min(1.0, float(round_number + 1) / float(warmup_rounds))
    return max(min_strength, base_strength * progress)


def _compute_class_counts(labels, num_classes=None):
    labels = np.asarray(labels).reshape(-1).astype(np.int64)
    if num_classes is None:
        num_classes = int(labels.max()) + 1 if labels.size > 0 else 0
    if labels.size == 0:
        return np.zeros(int(num_classes), dtype=np.float32)
    counts = np.bincount(labels, minlength=int(num_classes)).astype(np.float32)
    return counts


def _infer_num_classes(model):
    out_dim = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            out_dim = int(module.out_features)
    return out_dim


def _extract_class_counts(factors, out_dim):
    meta = factors.get('meta', None)
    if not isinstance(meta, dict) or 'class_counts' not in meta:
        return None
    counts = np.asarray(meta['class_counts'], dtype=np.float64).reshape(-1)
    if counts.size < out_dim:
        counts = np.pad(counts, (0, out_dim - counts.size), mode='constant')
    return counts[:out_dim]


def _uses_conv_channel_factor(factor, weight_tensor, a_factor):
    return (
        bool(factor.get('is_conv_channel_factor', False)) and
        weight_tensor.ndim == 4 and
        a_factor.shape[0] == weight_tensor.shape[1]
    )


def _conv_weight_to_channel_blocks(weight):
    out_channels, in_channels, kh, kw = weight.shape
    return weight.reshape(out_channels, in_channels, kh * kw)


def _channel_blocks_to_conv_weight(matrix, original_shape):
    out_channels, in_channels, kh, kw = original_shape
    return matrix.reshape(out_channels, in_channels, kh, kw).contiguous()


def _build_kfac_preconditioner(factors, damping, normalize_factors=False,
                               output_factor_strength=1.0, inv_eig_cap=-1.0,
                               output_reliability_power=1.0,
                               min_output_reliability=0.08):
    preconditioner = {}
    for name, factor in factors.items():
        if not isinstance(factor, dict) or 'A' not in factor:
            continue
        if output_factor_strength > 0.0 and 'G' not in factor:
            continue
        A = _prepare_kfac_factor(factor['A'].to(device).float(), damping,
                                 normalize_factors, strength=1.0)
        if output_factor_strength <= 0.0:
            G = None
        else:
            G_raw = factor['G'].to(device).float()
            rel = _output_factor_reliability(
                G_raw, factors, G_raw.shape[0],
                output_reliability_power, min_output_reliability
            )
            G = _prepare_output_factor(
                G_raw, damping, normalize_factors,
                output_factor_strength, rel
            )
        A_inv = _bounded_spd_inverse(A, inv_eig_cap)
        G_inv = None if G is None else _bounded_spd_inverse(G, inv_eig_cap)
        entry = {
            'A_inv': A_inv.detach(),
            'is_conv_channel_factor': bool(factor.get('is_conv_channel_factor', False))
        }
        if G_inv is not None:
            entry['G_inv'] = G_inv.detach()
        preconditioner[name + '.weight'] = entry
    return preconditioner


def _apply_kfac_preconditioner(model, preconditioner, strength=0.2):
    strength = _clamp01(strength)
    if strength <= 0.0:
        return
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in preconditioner or param.grad is None:
                continue
            prec = preconditioner[name]
            A_inv = prec['A_inv'].to(param.grad.device)
            G_inv = prec.get('G_inv', None)
            if G_inv is not None:
                G_inv = G_inv.to(param.grad.device)
            use_conv_channel_factor = (
                prec.get('is_conv_channel_factor', False) and
                param.grad.ndim == 4 and param.grad.shape[1] == A_inv.shape[0]
            )
            if use_conv_channel_factor:
                grad = _conv_weight_to_channel_blocks(param.grad)
            else:
                grad = param.grad.flatten(start_dim=1)
            if grad.shape[1] != A_inv.shape[0]:
                continue
            if use_conv_channel_factor:
                preconditioned = torch.einsum('ock,ca->oak', grad, A_inv)
            else:
                preconditioned = torch.matmul(grad, A_inv)
            if G_inv is not None:
                if grad.shape[0] != G_inv.shape[0]:
                    continue
                if use_conv_channel_factor:
                    preconditioned = torch.einsum('oi,ick->ock', G_inv, preconditioned)
                else:
                    preconditioned = torch.matmul(G_inv, preconditioned)
            if use_conv_channel_factor:
                preconditioned = _channel_blocks_to_conv_weight(preconditioned, param.grad.shape)
            else:
                preconditioned = preconditioned.view_as(param.grad)
            if strength < 1.0:
                preconditioned = param.grad * (1.0 - strength) + preconditioned * strength
            param.grad.copy_(preconditioned)


def _prepare_kfac_factor(mat, damping, normalize=True, strength=1.0):
    mat = _symmetrize(mat.float())
    dim = mat.size(0)
    eye = torch.eye(dim, dtype=mat.dtype, device=mat.device)

    if normalize:
        scale = torch.trace(mat) / max(dim, 1)
        if torch.isfinite(scale) and scale.item() > 1e-12:
            mat = mat / scale

    strength = _clamp01(strength)
    if strength < 1.0:
        mat = mat * strength + eye * (1.0 - strength)

    if damping > 0.0:
        mat = mat + damping * eye
    return _symmetrize(mat)


def _prepare_output_factor(mat, damping, normalize=True, strength=1.0, reliability=1.0):
    mat = _symmetrize(mat.float())
    dim = mat.size(0)
    eye = torch.eye(dim, dtype=mat.dtype, device=mat.device)

    if normalize:
        scale = torch.trace(mat) / max(dim, 1)
        if torch.isfinite(scale) and scale.item() > 1e-12:
            mat = mat / scale

    eff_strength = _clamp01(strength) * _clamp01(reliability)
    mat = eye * (1.0 - eff_strength) + mat * eff_strength
    if damping > 0.0:
        mat = mat + damping * eye
    return _symmetrize(mat)


def _output_factor_reliability(g_mat, factors, out_dim, power=1.0, min_reliability=0.08):
    power = max(float(power), 0.0)
    min_reliability = float(min_reliability)
    if power <= 0.0 or min_reliability >= 1.0:
        return 1.0

    rel = 1.0
    counts = _extract_class_counts(factors, out_dim)
    if counts is not None and counts.size > 0:
        present = float(np.sum(counts > 0))
        rel *= present / max(float(out_dim), 1.0)

    try:
        eigvals, _ = _stable_spd_eigh(g_mat, eps=1e-8)
        eigvals = torch.clamp(eigvals, min=1e-8)
        cond = (eigvals[-1] / eigvals[0]).detach().cpu().item()
        rel *= 1.0 / (1.0 + np.log1p(max(cond - 1.0, 0.0)))
    except torch._C._LinAlgError:
        rel *= min_reliability

    if power != 1.0:
        rel = rel ** power
    return max(min_reliability, min(1.0, float(rel)))


def _bounded_spd_inverse(mat, max_inverse_eig=100.0, eps=1e-8):
    eigvals, eigvecs = _stable_spd_eigh(mat, eps)
    eigvals = torch.clamp(eigvals, min=eps)
    inv_vals = torch.reciprocal(eigvals)
    if max_inverse_eig is not None and max_inverse_eig > 0:
        inv_vals = torch.clamp(inv_vals, max=float(max_inverse_eig))
    return torch.matmul(eigvecs * inv_vals.unsqueeze(0), eigvecs.transpose(0, 1))


def _clamp01(value):
    return max(0.0, min(1.0, float(value)))


def _spd_factor_mean(mats, weights):
    if len(mats) == 1:
        return mats[0]
    return _symmetrize(sum(mat * float(weights[idx]) for idx, mat in enumerate(mats)))


def _truncate_spd(mat, rank, eps=1e-8):
    mat = _symmetrize(mat.float())
    if rank is None:
        return mat
    rank = int(rank)
    dim = mat.size(0)
    if rank <= 0 or rank >= dim:
        return mat

    eigvals, eigvecs = _stable_spd_eigh(mat, eps)
    eigvals = torch.clamp(eigvals, min=eps)
    top_vals = eigvals[-rank:]
    top_vecs = eigvecs[:, -rank:]
    approx = torch.matmul(top_vecs * top_vals.unsqueeze(0), top_vecs.transpose(0, 1))

    tail_dim = dim - rank
    if tail_dim > 0:
        tail_energy = torch.clamp(eigvals[:-rank].sum() / tail_dim, min=eps)
        eye = torch.eye(dim, dtype=mat.dtype, device=mat.device)
        tail_projector = eye - torch.matmul(top_vecs, top_vecs.transpose(0, 1))
        approx = approx + tail_energy * tail_projector
    return _symmetrize(approx)


def _select_fedkpm_layer_names(model, layer_policy):
    eligible = [(name, module) for name, module in model.named_modules()
                if name != '' and isinstance(module, (torch.nn.Linear, torch.nn.Conv2d))]
    if len(eligible) == 0:
        return set()

    if isinstance(layer_policy, (list, tuple, set)):
        requested = set(str(item) for item in layer_policy)
        selected = [
            name for name, _ in eligible
            if name in requested or name.split('.')[-1] in requested or
            any(name.endswith('.' + item) for item in requested)
        ]
    else:
        policy = str(layer_policy).lower()
        if policy in ['all', 'full', 'kfac']:
            selected = [name for name, _ in eligible]
        elif policy in ['linear', 'fc', 'classifier']:
            selected = [name for name, module in eligible if isinstance(module, torch.nn.Linear)]
        elif policy in ['conv', 'convolution']:
            selected = [name for name, module in eligible if isinstance(module, torch.nn.Conv2d)]
        elif policy in ['last', 'last_layer']:
            selected = [eligible[-1][0]]
        elif policy in ['last_linear', 'classifier_only']:
            linear_layers = [name for name, module in eligible if isinstance(module, torch.nn.Linear)]
            selected = linear_layers[-1:] if len(linear_layers) > 0 else []
        elif policy in ['late', 'tail', 'high_level']:
            selected = [
                name for name, module in eligible
                if ('layer4' in name or name.endswith('.fc') or name.endswith('fc') or
                    'classifier' in name or 'head' in name or
                    isinstance(module, torch.nn.Linear))
            ]
        else:
            raise ValueError(f'Unsupported FedKPM-C layer policy: {layer_policy}')

    if len(selected) == 0:
        selected = [eligible[-1][0]]
    return set(selected)


def _symmetrize(mat):
    return 0.5 * (mat + mat.transpose(0, 1))


def _stable_spd_eigh(mat, eps=1e-8, max_tries=6):
    mat = _symmetrize(mat.float())
    mat = torch.nan_to_num(mat, nan=0.0, posinf=1e6, neginf=-1e6)
    dim = mat.size(0)
    eye = torch.eye(dim, dtype=mat.dtype, device=mat.device)
    trace_scale = torch.trace(mat).abs() / max(dim, 1)
    if not torch.isfinite(trace_scale) or trace_scale.item() <= 0.0:
        trace_scale = torch.tensor(1.0, dtype=mat.dtype, device=mat.device)

    jitter = float(eps)
    last_error = None
    for _ in range(max_tries):
        try:
            return torch.linalg.eigh(_symmetrize(mat + eye * (jitter * trace_scale)))
        except torch._C._LinAlgError as exc:
            last_error = exc
            jitter *= 10.0
    raise last_error


def _weighted_tensor_average(key, state_dicts, weights):
    first = state_dicts[0][key]
    if not torch.is_floating_point(first):
        return first.to(device)

    avg = torch.zeros_like(first, dtype=torch.float32, device=device)
    for idx, state_dict in enumerate(state_dicts):
        avg = avg + state_dict[key].to(device).float() * float(weights[idx])
    return avg.to(device)


def _estimate_fedkpm_factor_transfers(all_factors, n_model_params, factor_rank=-1):
    if n_model_params <= 0:
        return 0.0

    factor_payload = 0.0
    for factors in all_factors:
        for factor in factors.values():
            if not isinstance(factor, dict):
                continue
            factor_payload += _estimate_spd_factor_payload(factor.get('A'), factor_rank)
            if 'G' in factor:
                factor_payload += _estimate_spd_factor_payload(factor.get('G'), factor_rank)
    return factor_payload / float(n_model_params)


def _estimate_spd_factor_payload(mat, factor_rank=-1):
    if mat is None:
        return 0.0
    dim = int(mat.shape[0])
    try:
        rank = int(factor_rank)
    except Exception:
        rank = -1

    full_payload = float(dim * (dim + 1) // 2)
    if rank > 0 and rank < dim:
        low_rank_payload = float(dim * rank + rank + 1)
        return min(low_rank_payload, full_payload)
    return full_payload


def _has_kfac_factors_for_all_clients(module_name, all_factors):
    return all(module_name in factors for factors in all_factors)


def _create_fedkpm_summary_writer(method_name, data_path, data_obj_name, suffix, trial=True):
    try:
        return create_summary_writer(method_name, data_path, data_obj_name, suffix, trial)
    except FileNotFoundError:
        short_suffix = method_name + '_' + suffix[-40:]
        log_path = os.path.normpath(os.path.join(data_path, 'Runs_' + method_name, data_obj_name, short_suffix))
        os.makedirs(log_path, exist_ok=True)
        writer = SummaryWriter(log_path)
        log_dir = os.path.normpath(os.path.join(log_path, 'Logs'))
        os.makedirs(log_dir, exist_ok=True)
        return writer, log_dir
