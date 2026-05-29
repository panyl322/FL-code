import numpy as np
import time
from utils_libs import *
from utils_general import *
from Model.utils_models import *
from tensorboardX import SummaryWriter


def train_FedPM(data_obj, act_prob, learning_rate, batch_size, epoch,
                com_amount, print_per, weight_decay,
                model_func, init_model, sch_step, sch_gamma,
                save_period, suffix='', trial=True, data_path='', rand_seed=0,
                lr_decay_per_round=1, fedpm_mixing_damping=1.0,
                fedpm_precondition_damping=1.0, fedpm_cov_batch_size=-1,
                fedpm_precondition_local_grad=True, fedpm_compute_on_whole_data=True,
                fedpm_reset_covs=True, fedpm_cov_compute_frequency=1,
                fedpm_precondition_skip_first_round=False, fedpm_normalize_covs=False,
                fedpm_reduce_nondiag=-1.0):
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
    suffix = generate_valid_suffix('FedPM', base_params) + suffix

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
    writer, log_dir = _create_fedpm_summary_writer(data_path, data_obj.name, suffix, trial)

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
        client_covs_cache = [dict() for _ in range(n_client)]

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

            del clnt_models
            clnt_models = list(range(n_client))
            local_state_dicts = []
            local_covs = []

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

                clnt_models[clnt], client_covs_cache[clnt] = train_model_FedPM(
                    clnt_models[clnt], trn_x, trn_y, tst_x, tst_y,
                    learning_rate * (lr_decay_per_round ** i), batch_size, epoch, print_per,
                    weight_decay, data_obj.dataset, sch_step, sch_gamma,
                    client_covs=client_covs_cache[clnt],
                    round_number=i,
                    fedpm_precondition_local_grad=fedpm_precondition_local_grad,
                    fedpm_precondition_damping=fedpm_precondition_damping,
                    fedpm_cov_batch_size=fedpm_cov_batch_size,
                    fedpm_compute_on_whole_data=fedpm_compute_on_whole_data,
                    fedpm_reset_covs=fedpm_reset_covs,
                    fedpm_cov_compute_frequency=fedpm_cov_compute_frequency,
                    fedpm_precondition_skip_first_round=fedpm_precondition_skip_first_round,
                    fedpm_reduce_nondiag=fedpm_reduce_nondiag
                )

                local_covs.append(client_covs_cache[clnt])
                local_state_dicts.append(_copy_state_dict_to_cpu(clnt_models[clnt].state_dict()))
                clnt_params_list[clnt] = get_mdl_params([clnt_models[clnt]], n_par)[0]

            selected_weights = weight_list[selected_clnts].reshape(-1).astype(np.float64)
            selected_weights = selected_weights / np.sum(selected_weights)

            avg_model = fedpm_aggregate(
                model_func, local_state_dicts, local_covs, selected_weights,
                fedpm_mixing_damping=fedpm_mixing_damping,
                fedpm_normalize_covs=fedpm_normalize_covs,
                fedpm_reduce_nondiag=fedpm_reduce_nondiag
            )
            current_global_param = get_mdl_params([avg_model], n_par)[0]

            num_clients = len(selected_clnts)
            cov_transfers = _estimate_fedpm_cov_transfers(local_covs, n_par)
            model_transfers = num_clients * 2 + cov_transfers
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

    save_last_window_stats('FedPM', tst_perf_sel[:, 0], tst_perf_sel[:, 1], output_dir=log_dir)
    register_method_performance('FedPM', tst_perf_sel[:, 0], tst_perf_sel[:, 1], residual_metrics)
    writer.close()

    return fed_mdls_sel, tst_perf_sel


def train_model_FedPM(model, trn_x, trn_y, tst_x, tst_y, learning_rate, batch_size, epoch, print_per,
                      weight_decay, dataset_name, sch_step=1, sch_gamma=1,
                      client_covs=None, round_number=None, fedpm_precondition_local_grad=True,
                      fedpm_precondition_damping=1.0, fedpm_cov_batch_size=-1,
                      fedpm_compute_on_whole_data=True, fedpm_reset_covs=True,
                      fedpm_cov_compute_frequency=1, fedpm_precondition_skip_first_round=False,
                      fedpm_reduce_nondiag=-1.0):
    if not fedpm_compute_on_whole_data:
        raise NotImplementedError('This Fed-Code port follows FedPM-main regmean_compute_on_whole_data path.')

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

    client_covs = copy.deepcopy(client_covs) if client_covs is not None else {}
    preconditioner = {}
    reset_covs = False
    if (fedpm_precondition_local_grad and fedpm_compute_on_whole_data and
            not fedpm_precondition_skip_first_round):
        if len(client_covs) == 0:
            reset_covs = True
            client_covs = compute_fedpm_foof_covs(model, trn_x, trn_y, batch_size, dataset_name,
                                                  cov_batch_size=fedpm_cov_batch_size)
        preconditioner = _build_preconditioner(client_covs, fedpm_precondition_damping, fedpm_reduce_nondiag)

    if fedpm_reset_covs or reset_covs:
        client_covs = {}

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
                _apply_fedpm_preconditioner(model, preconditioner)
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

    for params in model.parameters():
        params.requires_grad = False
    model.eval()

    if fedpm_compute_on_whole_data:
        should_compute = True
        if round_number is not None and fedpm_cov_compute_frequency is not None:
            should_compute = ((round_number + 1) % fedpm_cov_compute_frequency) == 0
        if should_compute:
            client_covs = compute_fedpm_foof_covs(model, trn_x, trn_y, batch_size, dataset_name,
                                                  cov_batch_size=fedpm_cov_batch_size)

    return model, client_covs


def _create_fedpm_summary_writer(data_path, data_obj_name, suffix, trial=True):
    try:
        return create_summary_writer('FedPM', data_path, data_obj_name, suffix, trial)
    except FileNotFoundError:
        short_suffix = 'FedPM_' + suffix[-40:]
        log_path = os.path.normpath(os.path.join(data_path, 'Runs_FedPM', data_obj_name, short_suffix))
        os.makedirs(log_path, exist_ok=True)
        writer = SummaryWriter(log_path)
        log_dir = os.path.normpath(os.path.join(log_path, 'Logs'))
        os.makedirs(log_dir, exist_ok=True)
        return writer, log_dir


def compute_fedpm_foof_covs(model, trn_x, trn_y, batch_size, dataset_name, cov_batch_size=-1):
    covs = {}
    xn = {}
    conv_names = set()
    handles = []

    def update_whole_data_cov(name, xtx, count):
        xtx = xtx.detach()
        if name not in covs:
            covs[name] = xtx / count
            xn[name] = count
        else:
            covs[name] = (covs[name] * xn[name] + xtx) / (xn[name] + count)
            xn[name] += count

    def get_linear_hook(name):
        def hook(module, input, output):
            x = input[0].detach()
            x = x.reshape(-1, x.size(-1)).float()
            if x.size(0) == 0:
                return
            xtx = torch.matmul(x.transpose(0, 1), x)
            update_whole_data_cov(name, xtx, x.size(0))
        return hook

    def get_conv_hook(name):
        def hook(module, input, output):
            x = input[0].detach()
            x = _im2col_2d(x, module).float()
            if x.size(0) == 0 or x.size(-1) == 0:
                return
            out_size = x.shape[-1]
            xtx = torch.bmm(x, x.transpose(1, 2)).sum(dim=0).div(out_size)
            update_whole_data_cov(name, xtx, x.size(0))
        return hook

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_hook(get_linear_hook(name)))
        elif isinstance(module, torch.nn.Conv2d):
            handles.append(module.register_forward_hook(get_conv_hook(name)))
            conv_names.add(name)

    was_training = model.training
    model.eval()
    cov_dataset = Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name)
    if cov_batch_size != -1:
        if cov_batch_size <= 0 or cov_batch_size > len(cov_dataset):
            raise ValueError('fedpm_cov_batch_size must be -1 or in [1, len(train_dataset)].')
        subset_indices = torch.randperm(len(cov_dataset))[:cov_batch_size]
        cov_dataset = torch.utils.data.Subset(cov_dataset, subset_indices)

    cov_gen = data.DataLoader(cov_dataset,
                              batch_size=batch_size,
                              shuffle=False)

    with torch.inference_mode():
        for batch_x, _ in cov_gen:
            batch_x = batch_x.to(device)
            model(batch_x)

    for handle in handles:
        handle.remove()

    model.train(was_training)

    covs = {name: cov.detach().cpu() for name, cov in covs.items()}

    if conv_names:
        covs['meta_info'] = {'conv_2d': sorted(list(conv_names))}
    return covs


def fedpm_aggregate(model_func, state_dicts, all_covs, weights,
                    fedpm_mixing_damping=1.0, fedpm_normalize_covs=False,
                    fedpm_reduce_nondiag=-1.0):
    aggregated_state = {}

    for key in state_dicts[0].keys():
        h_avged = False
        if key.endswith('.weight'):
            module_name = key[:-len('.weight')]
            if _has_covariance_for_all_clients(module_name, all_covs):
                first_param = state_dicts[0][key]
                cov_dim = all_covs[0][module_name].shape[0]
                if first_param.ndim >= 2 and int(np.prod(first_param.shape[1:])) == cov_dim:
                    aggregated = _fedpm_preconditioned_weight_average(
                        key, module_name, state_dicts, all_covs, weights,
                        fedpm_mixing_damping, fedpm_normalize_covs, fedpm_reduce_nondiag
                    )
                    if aggregated is not None:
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


def _fedpm_preconditioned_weight_average(key, module_name, state_dicts, all_covs, weights,
                                         mixing_damping, normalize_covs, reduce_nondiag):
    is_conv_2d = _is_conv_cov(module_name, all_covs[0])
    covs = []
    cov_m_ws = []
    original_shape = state_dicts[0][key].shape

    for idx, state_dict in enumerate(state_dicts):
        param_cov = all_covs[idx][module_name].to(device).float() * float(weights[idx])
        param_cov = _regularize_covariance(param_cov, mixing_damping, reduce_nondiag, normalize_covs)
        param = state_dict[key].to(device).float()

        if param.ndim > 2:
            param = param.view(param.size(0), -1)

        if param_cov.shape[0] != param.shape[1]:
            return None

        if is_conv_2d:
            cov_m_ws.append(torch.matmul(param, param_cov))
        else:
            cov_m_ws.append(torch.matmul(param_cov, param.transpose(0, 1)))
        covs.append(param_cov)

    sum_cov = sum(covs)
    sum_cov_m_ws = sum(cov_m_ws)
    sum_cov_inv = _safe_matrix_inverse(sum_cov, exit_on_error=True)

    if is_conv_2d:
        aggregated = torch.matmul(sum_cov_m_ws, sum_cov_inv).view(original_shape)
    else:
        aggregated = torch.matmul(sum_cov_inv, sum_cov_m_ws).transpose(0, 1).view(original_shape)

    return aggregated.detach()


def _weighted_tensor_average(key, state_dicts, weights):
    first = state_dicts[0][key]
    if not torch.is_floating_point(first):
        return first.to(device)

    avg = torch.zeros_like(first, dtype=torch.float32, device=device)
    for idx, state_dict in enumerate(state_dicts):
        avg = avg + state_dict[key].to(device).float() * float(weights[idx])
    return avg.to(device)


def _estimate_fedpm_cov_transfers(all_covs, n_model_params):
    if n_model_params <= 0:
        return 0.0

    cov_payload = 0.0
    for covs in all_covs:
        for cov in covs.values():
            if isinstance(cov, dict):
                continue
            cov_payload += _estimate_symmetric_matrix_payload(cov)
    return cov_payload / float(n_model_params)


def _estimate_symmetric_matrix_payload(mat):
    if mat is None:
        return 0.0
    dim = int(mat.shape[0])
    return float(dim * (dim + 1) // 2)


def _build_preconditioner(covs, damping, reduce_nondiag):
    preconditioner = {}
    for name, cov in covs.items():
        if isinstance(cov, dict):
            continue
        cov = _regularize_covariance(cov.to(device).float(), damping, reduce_nondiag, normalize=False)
        try:
            chol = torch.linalg.cholesky(cov)
            cov_inv = torch.cholesky_inverse(chol)
        except Exception:
            try:
                cov_inv = torch.inverse(cov)
            except Exception:
                cov_inv = torch.eye(cov.size(0), device=device)
        preconditioner[name + '.weight'] = cov_inv.detach()
    return preconditioner


def _apply_fedpm_preconditioner(model, preconditioner):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in preconditioner or param.grad is None:
                continue
            cov_inv = preconditioner[name].to(param.grad.device)
            grad = param.grad.flatten(start_dim=1)
            if grad.shape[1] != cov_inv.shape[0]:
                continue
            param.grad.copy_(torch.matmul(grad, cov_inv).view_as(param.grad))


def _reduce_non_diag(cov_mat, a):
    diag_weight = torch.diag(torch.ones(cov_mat.size(0), device=cov_mat.device) - a)
    non_diag_weight = torch.zeros_like(diag_weight).fill_(a)
    weight = diag_weight + non_diag_weight
    return cov_mat * weight


def _regularize_covariance(cov, damping, reduce_nondiag, normalize=False):
    cov = cov.float()
    if normalize:
        norm = torch.linalg.matrix_norm(cov)
        if torch.isfinite(norm) and norm.item() > 0:
            cov = cov / norm

    if reduce_nondiag >= 0.0:
        cov = _reduce_non_diag(cov, reduce_nondiag)
    elif damping > 0.0:
        eye = torch.diag_embed(torch.full((cov.size(0),), damping, device=cov.device, dtype=cov.dtype))
        cov = cov.add(eye)
    return cov


def _safe_matrix_inverse(matrix, exit_on_error=False):
    try:
        chol = torch.linalg.cholesky(matrix)
        return torch.cholesky_inverse(chol)
    except Exception:
        try:
            return torch.inverse(matrix)
        except Exception as exc:
            if exit_on_error:
                raise RuntimeError(f'Error inverting covariance matrix: {exc}') from exc
            return torch.linalg.pinv(matrix)


def _im2col_2d(x, conv2d):
    if x.ndim != 4:
        raise ValueError(f'x.ndim has to be 4. Got {x.ndim}.')
    if not isinstance(conv2d, torch.nn.Conv2d):
        raise TypeError(f'conv2d has to be {torch.nn.Conv2d}. Got {type(conv2d)}.')

    if conv2d.dilation != (1, 1):
        padding = conv2d.padding if conv2d.padding != 'valid' else (0, 0)
        return F.unfold(x, conv2d.kernel_size, dilation=conv2d.dilation,
                        padding=padding, stride=conv2d.stride)

    ph, pw = conv2d.padding if conv2d.padding != 'valid' else (0, 0)
    kh, kw = conv2d.kernel_size
    sy, sx = conv2d.stride
    if ph + pw > 0:
        x = F.pad(x, (pw, pw, ph, ph)).data
    x = x.unfold(2, kh, sy)
    x = x.unfold(3, kw, sx)
    x = x.permute(0, 1, 4, 5, 2, 3).contiguous()
    x = x.view(x.size(0), x.size(1) * x.size(2) * x.size(3), x.size(4) * x.size(5))
    return x


def _has_covariance_for_all_clients(module_name, all_covs):
    return all(module_name in covs for covs in all_covs)


def _is_conv_cov(module_name, covs):
    return ('meta_info' in covs and
            'conv_2d' in covs['meta_info'] and
            module_name in covs['meta_info']['conv_2d'])


def _copy_state_dict_to_cpu(state_dict):
    return {key: value.detach().cpu().clone() for key, value in state_dict.items()}
