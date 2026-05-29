import numpy as np
import time
from utils_libs import *
from utils_general import *
from Model.utils_models import *
from tensorboardX import SummaryWriter
from .utils_methods_FedAvg import train_model_avg
from .utils_methods_FedPM import _copy_state_dict_to_cpu


def train_FedAPC(data_obj, act_prob, learning_rate, batch_size, epoch,
                 com_amount, print_per, weight_decay,
                 model_func, init_model, sch_step, sch_gamma,
                 save_period, suffix='', trial=True, data_path='', rand_seed=0,
                 lr_decay_per_round=1, fedapc_keep_ratio=0.5,
                 fedapc_cov_batch_size=-1, fedapc_layer_policy='all',
                 fedapc_min_keep=1, fedapc_score_power=0.5,
                 fedapc_use_error_feedback=True,
                 fedapc_global_budget=True,
                 fedapc_protect_critical_layers=False,
                 fedapc_full_sync_period=0):
    """
    FedAPC: Activation-covariance guided Pruned Communication.

    中文含义：激活协方差引导的联邦通信剪枝。
    客户端仍训练完整模型，但上传时用输入侧 A 的对角信息选择重要结构化更新；
    未上传的更新进入误差反馈缓存，下一轮继续累积。

    fedapc_keep_ratio：普通可剪枝层的结构化更新保留比例。
    fedapc_score_power：A 对角重要性的幂指数；小于 1 表示降低对 A 的过度依赖。
    fedapc_global_budget：是否在客户端内做全局通信预算分配，而不是每层固定剪同样比例。
    fedapc_protect_critical_layers：是否完整上传首层、layer1 和分类头等敏感层。
    fedapc_full_sync_period：每隔多少轮完整上传一次，用于释放误差反馈残差；<=0 表示关闭。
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
        'seed': rand_seed,
        'keep': fedapc_keep_ratio,
        'ef': fedapc_use_error_feedback,
        'gb': fedapc_global_budget,
        'protect': fedapc_protect_critical_layers,
        'fsync': fedapc_full_sync_period
    }
    suffix = generate_valid_suffix('FedAPC', base_params) + suffix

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
    writer, log_dir = _create_fedapc_summary_writer(data_path, data_obj.name, suffix, trial)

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
        total_model_transfers = 0.0
        error_feedback_cache = [dict() for _ in range(n_client)]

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
            client_updates = []
            upload_payload = 0.0
            global_state = _copy_state_dict_to_cpu(avg_model.state_dict())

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

                clnt_models[clnt] = train_model_avg(
                    clnt_models[clnt], trn_x, trn_y, tst_x, tst_y,
                    learning_rate * (lr_decay_per_round ** i), batch_size, epoch, print_per,
                    weight_decay, data_obj.dataset, sch_step, sch_gamma
                )

                act_stats = compute_fedapc_activation_stats(
                    clnt_models[clnt], trn_x, trn_y, batch_size, data_obj.dataset,
                    cov_batch_size=fedapc_cov_batch_size,
                    layer_policy=fedapc_layer_policy
                )
                local_state = _copy_state_dict_to_cpu(clnt_models[clnt].state_dict())
                sparse_update, new_residual, client_payload = _fedapc_build_sparse_update(
                    local_state, global_state, error_feedback_cache[clnt], act_stats,
                    fedapc_keep_ratio, fedapc_min_keep, fedapc_score_power,
                    fedapc_use_error_feedback, round_number=i,
                    global_budget=fedapc_global_budget,
                    protect_critical_layers=fedapc_protect_critical_layers,
                    full_sync_period=fedapc_full_sync_period
                )
                error_feedback_cache[clnt] = new_residual
                client_updates.append(sparse_update)
                upload_payload += client_payload
                clnt_params_list[clnt] = get_mdl_params([clnt_models[clnt]], n_par)[0]

            selected_weights = weight_list[selected_clnts].reshape(-1).astype(np.float64)
            selected_weights = selected_weights / np.sum(selected_weights)

            avg_model = fedapc_aggregate(model_func, global_state, client_updates, selected_weights)
            current_global_param = get_mdl_params([avg_model], n_par)[0]

            num_clients = len(selected_clnts)
            model_transfers = num_clients + upload_payload / float(n_par)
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

    save_last_window_stats('FedAPC', tst_perf_sel[:, 0], tst_perf_sel[:, 1], output_dir=log_dir)
    register_method_performance('FedAPC', tst_perf_sel[:, 0], tst_perf_sel[:, 1], residual_metrics)
    writer.close()

    return fed_mdls_sel, tst_perf_sel


def compute_fedapc_activation_stats(model, trn_x, trn_y, batch_size, dataset_name,
                                    cov_batch_size=-1, layer_policy='all'):
    stats = {}
    handles = []
    selected_names = _select_fedapc_layer_names(model, layer_policy)

    def update_diag(name, diag_sum, count, is_conv_channel):
        diag_sum = diag_sum.detach()
        if name not in stats:
            stats[name] = {
                'diag_sum': diag_sum,
                'count': int(count),
                'is_conv_channel': bool(is_conv_channel)
            }
        else:
            stats[name]['diag_sum'] = stats[name]['diag_sum'] + diag_sum
            stats[name]['count'] += int(count)

    def get_linear_hook(name):
        def hook(module, input, output):
            x = input[0].detach()
            x = x.reshape(-1, x.size(-1)).float()
            if x.size(0) == 0:
                return
            update_diag(name, torch.sum(x * x, dim=0), x.size(0), False)
        return hook

    def get_conv_hook(name):
        def hook(module, input, output):
            x = input[0].detach().float()
            if x.ndim != 4 or x.size(0) == 0:
                return
            diag_sum = torch.sum(x * x, dim=(0, 2, 3))
            count = x.size(0) * x.size(2) * x.size(3)
            update_diag(name, diag_sum, count, True)
        return hook

    for name, module in model.named_modules():
        if name not in selected_names:
            continue
        if isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_hook(get_linear_hook(name)))
        elif isinstance(module, torch.nn.Conv2d):
            handles.append(module.register_forward_hook(get_conv_hook(name)))

    was_training = model.training
    model.eval()
    cov_dataset = Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name)
    if cov_batch_size != -1:
        if cov_batch_size <= 0 or cov_batch_size > len(cov_dataset):
            raise ValueError('fedapc_cov_batch_size must be -1 or in [1, len(train_dataset)].')
        subset_indices = torch.randperm(len(cov_dataset))[:cov_batch_size]
        cov_dataset = torch.utils.data.Subset(cov_dataset, subset_indices)

    cov_gen = data.DataLoader(cov_dataset, batch_size=batch_size, shuffle=False)
    with torch.inference_mode():
        for batch_x, _ in cov_gen:
            batch_x = batch_x.to(device)
            model(batch_x)

    for handle in handles:
        handle.remove()
    model.train(was_training)

    out = {}
    for name, item in stats.items():
        count = max(int(item['count']), 1)
        out[name] = {
            'diag': (item['diag_sum'] / count).detach().cpu(),
            'is_conv_channel': item['is_conv_channel']
        }
    return out


def fedapc_aggregate(model_func, global_state_dict, client_updates, weights):
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    weights = weights / np.maximum(weights.sum(), 1e-12)

    aggregated_state = {}
    for key, global_tensor in global_state_dict.items():
        if torch.is_floating_point(global_tensor):
            avg_delta = torch.zeros_like(global_tensor, dtype=torch.float32, device=device)
            for idx, update in enumerate(client_updates):
                avg_delta = avg_delta + update[key].to(device).float() * float(weights[idx])
            aggregated_state[key] = (global_tensor.to(device).float() + avg_delta).detach()
        else:
            aggregated_state[key] = global_tensor.to(device)

    avg_model = model_func().to(device)
    avg_model.load_state_dict(aggregated_state, strict=False)
    avg_model.eval()
    for params in avg_model.parameters():
        params.requires_grad = False
    return avg_model


def _fedapc_build_sparse_update(local_state, global_state, residual_state, activation_stats,
                                keep_ratio, min_keep, score_power, use_error_feedback,
                                round_number=None, global_budget=True,
                                protect_critical_layers=False,
                                full_sync_period=0):
    sparse_update = {}
    new_residual = {}
    payload = 0.0

    keep_ratio = _clamp_ratio(keep_ratio)
    min_keep = max(int(min_keep), 1)
    score_power = max(float(score_power), 0.0)
    dense_deltas = {}
    mask_specs = {}

    for key, global_tensor in global_state.items():
        local_tensor = local_state[key]
        if not torch.is_floating_point(global_tensor):
            continue

        delta = local_tensor.float() - global_tensor.float()
        if use_error_feedback:
            prev_residual = residual_state.get(key, torch.zeros_like(delta))
            delta = delta + prev_residual.float()
        dense_deltas[key] = delta
        mask_specs[key] = _fedapc_score_groups(
            key, delta, activation_stats, score_power,
            round_number, protect_critical_layers, full_sync_period
        )

    if global_budget:
        masks = _fedapc_make_global_budget_masks(dense_deltas, mask_specs, keep_ratio, min_keep)
    else:
        masks = {
            key: _fedapc_make_layerwise_mask_from_spec(dense_deltas[key], spec, keep_ratio, min_keep)
            for key, spec in mask_specs.items()
        }

    for key, global_tensor in global_state.items():
        if not torch.is_floating_point(global_tensor):
            continue

        delta_to_send = dense_deltas[key]
        mask = masks.get(key, None)
        if mask is None:
            sparse_delta = delta_to_send
            sent_elements = float(delta_to_send.numel())
        else:
            sparse_delta = delta_to_send * mask
            sent_elements = _fedapc_mask_payload(mask, delta_to_send)

        sparse_update[key] = sparse_delta.detach().cpu()
        if use_error_feedback:
            new_residual[key] = (delta_to_send - sparse_delta).detach().cpu()
        payload += sent_elements

    return sparse_update, new_residual, payload


def _fedapc_score_groups(key, delta, activation_stats, score_power, round_number,
                         protect_critical_layers, full_sync_period):
    module_name = key[:-len('.weight')]
    if not key.endswith('.weight'):
        return None
    if _fedapc_effective_keep_ratio(key, 0.5, round_number,
                                    protect_critical_layers,
                                    full_sync_period) >= 1.0:
        return None
    if module_name not in activation_stats:
        return None

    diag = activation_stats[module_name]['diag'].to(delta.device).float().clamp_min(0.0)
    if diag.numel() == 0:
        return None
    if score_power != 1.0:
        diag = torch.pow(diag + 1e-12, score_power)

    if delta.ndim == 2 and diag.numel() == delta.shape[1]:
        scores = diag * torch.sum(delta * delta, dim=0)
        costs = torch.full_like(scores, fill_value=float(delta.shape[0]))
        return {'scores': scores, 'costs': costs, 'kind': 'linear'}

    if delta.ndim == 4 and diag.numel() == delta.shape[1]:
        scores = diag * torch.sum(delta * delta, dim=(0, 2, 3))
        group_cost = float(delta.shape[0] * delta.shape[2] * delta.shape[3])
        costs = torch.full_like(scores, fill_value=group_cost)
        return {'scores': scores, 'costs': costs, 'kind': 'conv'}

    return None


def _fedapc_make_layerwise_mask_from_spec(delta, spec, keep_ratio, min_keep):
    if spec is None or keep_ratio >= 1.0:
        return None

    scores = spec['scores']
    keep = _fedapc_keep_count(scores.numel(), keep_ratio, min_keep)
    if keep >= scores.numel():
        return None
    idx = torch.topk(scores, keep, largest=True).indices
    return _fedapc_indices_to_mask(delta, idx)


def _fedapc_make_global_budget_masks(dense_deltas, mask_specs, keep_ratio, min_keep):
    if keep_ratio >= 1.0:
        return {key: None for key in dense_deltas.keys()}

    full_payload = sum(float(delta.numel()) for delta in dense_deltas.values())
    target_payload = max(1.0, full_payload * keep_ratio)
    masks = {key: None for key in dense_deltas.keys()}
    candidates = []
    protected_payload = 0.0

    for key, delta in dense_deltas.items():
        spec = mask_specs.get(key)
        if spec is None:
            protected_payload += float(delta.numel())
            continue
        scores = spec['scores'].detach().float()
        costs = spec['costs'].detach().float().clamp_min(1.0)
        density = scores / costs
        for idx in range(scores.numel()):
            candidates.append((float(density[idx].item()), key, idx, float(costs[idx].item())))

    budget = target_payload - protected_payload
    if budget <= 0 or len(candidates) == 0:
        return {
            key: _fedapc_make_layerwise_mask_from_spec(dense_deltas[key], mask_specs.get(key), 0.05, min_keep)
            for key in dense_deltas.keys()
        }

    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen = {key: [] for key, spec in mask_specs.items() if spec is not None}
    used = 0.0
    for _, key, idx, cost in candidates:
        if used + cost > budget and len(chosen[key]) >= min_keep:
            continue
        chosen[key].append(idx)
        used += cost
        if used >= budget:
            break

    for key, spec in mask_specs.items():
        if spec is None:
            masks[key] = None
            continue
        if len(chosen.get(key, [])) < min_keep:
            scores = spec['scores']
            extra = torch.topk(scores, min(min_keep, scores.numel()), largest=True).indices.detach().cpu().tolist()
            chosen[key] = list(set(chosen.get(key, []) + extra))
        idx = torch.tensor(chosen[key], dtype=torch.long, device=dense_deltas[key].device)
        if idx.numel() >= spec['scores'].numel():
            masks[key] = None
        else:
            masks[key] = _fedapc_indices_to_mask(dense_deltas[key], idx)

    return masks


def _fedapc_indices_to_mask(delta, idx):
    if delta.ndim == 2:
        mask = torch.zeros((delta.shape[1],), dtype=delta.dtype, device=delta.device)
        mask[idx] = 1.0
        return mask.view(1, -1)
    if delta.ndim == 4:
        mask = torch.zeros((delta.shape[1],), dtype=delta.dtype, device=delta.device)
        mask[idx] = 1.0
        return mask.view(1, -1, 1, 1)
    return None


def _fedapc_effective_keep_ratio(key, keep_ratio, round_number,
                                 protect_critical_layers=False,
                                 full_sync_period=0):
    if full_sync_period is not None and int(full_sync_period) > 0 and round_number is not None:
        if (int(round_number) + 1) % int(full_sync_period) == 0:
            return 1.0

    if protect_critical_layers and key.endswith('.weight'):
        module_name = key[:-len('.weight')]
        short_name = module_name.split('.')[-1]
        if (
            short_name in ['conv1', 'fc', 'classifier', 'head'] or
            module_name.endswith('.fc') or
            module_name.endswith('classifier') or
            module_name.endswith('head') or
            module_name.startswith('layer1')
        ):
            return 1.0

    return keep_ratio


def _fedapc_mask_payload(mask, delta):
    if mask.ndim == 2 and delta.ndim == 2:
        kept = torch.count_nonzero(mask).item()
        return float(kept * delta.shape[0] + kept)
    if mask.ndim == 4 and delta.ndim == 4:
        kept = torch.count_nonzero(mask.reshape(-1)).item()
        return float(kept * delta.shape[0] * delta.shape[2] * delta.shape[3] + kept)
    return float(torch.count_nonzero(mask).item())


def _fedapc_keep_count(dim, keep_ratio, min_keep):
    keep = int(np.ceil(float(dim) * float(keep_ratio)))
    keep = max(int(min_keep), keep)
    return min(int(dim), keep)


def _select_fedapc_layer_names(model, layer_policy):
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
        if policy in ['all', 'full']:
            selected = [name for name, _ in eligible]
        elif policy in ['linear', 'fc', 'classifier']:
            selected = [name for name, module in eligible if isinstance(module, torch.nn.Linear)]
        elif policy in ['conv', 'convolution']:
            selected = [name for name, module in eligible if isinstance(module, torch.nn.Conv2d)]
        elif policy in ['last', 'last_layer']:
            selected = [eligible[-1][0]]
        elif policy in ['late', 'tail', 'high_level']:
            selected = [
                name for name, module in eligible
                if ('layer4' in name or name.endswith('.fc') or name.endswith('fc') or
                    'classifier' in name or 'head' in name or
                    isinstance(module, torch.nn.Linear))
            ]
        else:
            raise ValueError(f'Unsupported FedAPC layer policy: {layer_policy}')

    if len(selected) == 0:
        selected = [eligible[-1][0]]
    return set(selected)


def _clamp_ratio(value):
    return max(0.0, min(1.0, float(value)))


def _create_fedapc_summary_writer(data_path, data_obj_name, suffix, trial=True):
    try:
        return create_summary_writer('FedAPC', data_path, data_obj_name, suffix, trial)
    except FileNotFoundError:
        short_suffix = 'FedAPC_' + suffix[-40:]
        log_path = os.path.normpath(os.path.join(data_path, 'Runs_FedAPC', data_obj_name, short_suffix))
        os.makedirs(log_path, exist_ok=True)
        writer = SummaryWriter(log_path)
        log_dir = os.path.normpath(os.path.join(log_path, 'Logs'))
        os.makedirs(log_dir, exist_ok=True)
        return writer, log_dir
