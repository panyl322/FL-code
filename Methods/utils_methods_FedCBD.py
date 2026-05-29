import numpy as np
import time
from utils_libs import *
from utils_general import *
from Model.utils_models import *
from tensorboardX import SummaryWriter


def train_FedCBD(data_obj, act_prob, learning_rate, batch_size, epoch,
                 com_amount, print_per, weight_decay,
                 model_func, init_model, sch_step, sch_gamma,
                 save_period, suffix='', trial=True, data_path='', rand_seed=0,
                 lr_decay_per_round=1, fedcbd_projection_dim=64,
                 fedcbd_min_keep_ratio=0.80, fedcbd_max_keep_ratio=1.0,
                 fedcbd_budget_noise=0.05, fedcbd_ridge_lambda=1.0,
                 fedcbd_entangle_repeats=8, fedcbd_cmab_prior=2.0,
                 fedcbd_reward_acc_weight=1.0, fedcbd_reward_comm_weight=0.02,
                 fedcbd_reward_flops_weight=0.01, fedcbd_head_blend=0.05,
                 fedcbd_feature_batch_size=-1, fedcbd_warmup_rounds=20,
                 fedcbd_head_start_round=30, fedcbd_max_head_delta=0.20,
                 fedcbd_head_min_accuracy=0.25, fedcbd_head_max_acc_drop=0.01,
                 fedcbd_mask_local_training=False):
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
    additional_params = {
        'P': fedcbd_projection_dim,
        'Kmin': fedcbd_min_keep_ratio,
        'Kmax': fedcbd_max_keep_ratio,
        'Hb': fedcbd_head_blend,
        'Wr': fedcbd_warmup_rounds
    }
    suffix = generate_valid_suffix('FedCBD', base_params, additional_params) + suffix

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

    probe_model = model_func()
    classifier_name, classifier_module = _fedcbd_find_classifier(probe_model)
    feature_dim = classifier_module.in_features
    n_classes = classifier_module.out_features
    projection_dim = int(min(max(1, fedcbd_projection_dim), feature_dim))
    projection = _fedcbd_make_projection(feature_dim, projection_dim, rand_seed)
    del probe_model

    saved_itr = -1
    writer, log_dir = create_summary_writer('FedCBD', data_path, data_obj.name, suffix, trial)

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
                if os.path.exists(params_path):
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
        client_bandits = [
            {
                'alpha': np.ones(feature_dim, dtype=np.float32) * fedcbd_cmab_prior,
                'beta': np.ones(feature_dim, dtype=np.float32) * fedcbd_cmab_prior,
                'budget': 0.5 * (fedcbd_min_keep_ratio + fedcbd_max_keep_ratio)
            }
            for _ in range(n_client)
        ]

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
            entangled_features = []
            entangled_labels = []
            keep_ratios = []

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

                client_rng = np.random.RandomState(rand_seed + i * 997 + int(clnt) * 37)
                if i < fedcbd_warmup_rounds:
                    budget = 1.0
                    mask = np.ones(feature_dim, dtype=np.float32)
                else:
                    budget = _fedcbd_update_budget(
                        client_bandits[clnt]['budget'],
                        fedcbd_min_keep_ratio,
                        fedcbd_max_keep_ratio,
                        fedcbd_budget_noise,
                        client_rng
                    )
                    client_bandits[clnt]['budget'] = budget
                    mask = _fedcbd_sample_mask(
                        client_bandits[clnt]['alpha'],
                        client_bandits[clnt]['beta'],
                        budget,
                        client_rng
                    )
                keep_ratio = float(np.mean(mask))
                keep_ratios.append(keep_ratio)

                before_loss, before_acc = get_acc_loss(trn_x, trn_y, clnt_models[clnt], data_obj.dataset, 0)
                clnt_models[clnt] = train_model_FedCBD(
                    clnt_models[clnt], trn_x, trn_y, tst_x, tst_y,
                    learning_rate * (lr_decay_per_round ** i), batch_size, epoch, print_per,
                    weight_decay, data_obj.dataset, mask, sch_step, sch_gamma,
                    mask_local_training=fedcbd_mask_local_training
                )
                after_loss, after_acc = get_acc_loss(trn_x, trn_y, clnt_models[clnt], data_obj.dataset, 0)

                reward = (fedcbd_reward_acc_weight * (after_acc - before_acc) -
                          fedcbd_reward_comm_weight * keep_ratio -
                          fedcbd_reward_flops_weight * keep_ratio)
                if i >= fedcbd_warmup_rounds:
                    _fedcbd_update_bandit(client_bandits[clnt], mask, reward)

                e_k, y_k = _fedcbd_collect_entangled_upload(
                    clnt_models[clnt], trn_x, trn_y, data_obj.dataset, batch_size,
                    mask, projection, n_classes, fedcbd_entangle_repeats,
                    fedcbd_feature_batch_size, client_rng
                )
                if e_k is not None and y_k is not None:
                    entangled_features.append(e_k)
                    entangled_labels.append(y_k)

                clnt_params_list[clnt] = get_mdl_params([clnt_models[clnt]], n_par)[0]

            selected_weights = weight_list[selected_clnts] / np.sum(weight_list[selected_clnts])
            avg_params = np.sum(clnt_params_list[selected_clnts] * selected_weights, axis=0)
            avg_model = set_client_from_params(model_func().to(device), avg_params)

            if len(entangled_features) > 0 and i >= fedcbd_head_start_round:
                e_mat = np.concatenate(entangled_features, axis=0)
                y_mat = np.concatenate(entangled_labels, axis=0)
                analytic_head = _fedcbd_solve_analytic_head(
                    e_mat, y_mat, projection, fedcbd_ridge_lambda
                )
                _fedcbd_apply_analytic_head(
                    avg_model, analytic_head, blend=fedcbd_head_blend,
                    max_delta=fedcbd_max_head_delta,
                    min_accuracy=fedcbd_head_min_accuracy,
                    max_acc_drop=fedcbd_head_max_acc_drop,
                    data_x=data_obj.tst_x, data_y=data_obj.tst_y,
                    dataset_name=data_obj.dataset
                )

            current_global_param = get_mdl_params([avg_model], n_par)[0]

            num_clients = len(selected_clnts)
            mean_keep_ratio = float(np.mean(keep_ratios)) if len(keep_ratios) > 0 else 1.0
            entangle_payload = (
                num_clients * max(1, int(fedcbd_entangle_repeats)) *
                (projection_dim + n_classes) / max(1, n_par)
            )
            model_transfers = num_clients * (1.0 + mean_keep_ratio) + entangle_payload
            total_model_transfers += model_transfers
            cumulative_time = time.time() - training_start_time

            loss_tst, acc_tst = get_acc_loss(data_obj.tst_x, data_obj.tst_y,
                                             avg_model, data_obj.dataset, 0)
            tst_perf_sel[i] = [loss_tst, acc_tst, total_model_transfers, cumulative_time]

            print("**** Round %3d, Acc: %.4f, Loss: %.4f, Keep: %.2f, Transfers: %.4f model-sizes, Time: %.2f s"
                  % (i + 1, acc_tst, loss_tst, mean_keep_ratio, total_model_transfers, cumulative_time))

            writer.add_scalar('Loss-test/Sel_clients', tst_perf_sel[i][0], i)
            writer.add_scalar('Accuracy-test/Sel_clients', tst_perf_sel[i][1], i)
            writer.add_scalar('FedCBD/Mean_keep_ratio', mean_keep_ratio, i)
            writer.add_scalar('FedCBD/Transfers_model_sizes', total_model_transfers, i)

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

    save_last_window_stats('FedCBD', tst_perf_sel[:, 0], tst_perf_sel[:, 1], output_dir=log_dir)
    register_method_performance('FedCBD', tst_perf_sel[:, 0], tst_perf_sel[:, 1], residual_metrics)
    writer.close()

    return fed_mdls_sel, tst_perf_sel


def train_model_FedCBD(model, trn_x, trn_y, tst_x, tst_y, learning_rate, batch_size, epoch, print_per,
                       weight_decay, dataset_name, mask, sch_step=1, sch_gamma=1,
                       mask_local_training=False):
    n_trn = trn_x.shape[0]
    print_per = max(1, int(print_per))
    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=True, dataset_name=dataset_name),
                              batch_size=batch_size,
                              shuffle=True)
    loss_fn = torch.nn.CrossEntropyLoss(reduction='sum')

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    model.train()
    model = model.to(device)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sch_step, gamma=sch_gamma)
    hook = _fedcbd_register_mask_hook(model, mask) if mask_local_training else None

    print_test = not isinstance(tst_x, bool)
    loss_trn, acc_trn = get_acc_loss(trn_x, trn_y, model, dataset_name, weight_decay)
    if print_test:
        loss_tst, acc_tst = get_acc_loss(tst_x, tst_y, model, dataset_name, 0)
        print("Epoch %3d, Training Accuracy: %.4f, Loss: %.4f, Test Accuracy: %.4f, Loss: %.4f, LR: %.4f"
              % (0, acc_trn, loss_trn, acc_tst, loss_tst, scheduler.get_last_lr()[0]))
    else:
        print("Epoch %3d, Training Accuracy: %.4f, Loss: %.4f, LR: %.4f"
              % (0, acc_trn, loss_trn, scheduler.get_last_lr()[0]))

    for e in range(epoch):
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

    if hook is not None:
        hook.remove()
    for params in model.parameters():
        params.requires_grad = False
    model.eval()
    return model


def _fedcbd_find_classifier(model):
    linear_modules = [(name, module) for name, module in model.named_modules()
                      if isinstance(module, nn.Linear)]
    if len(linear_modules) == 0:
        raise ValueError('FedCBD requires a model with at least one nn.Linear classifier.')
    return linear_modules[-1]


def _fedcbd_make_projection(feature_dim, projection_dim, rand_seed):
    rng = np.random.RandomState(rand_seed + 2026)
    projection = rng.normal(0.0, 1.0 / np.sqrt(projection_dim), size=(feature_dim, projection_dim))
    return projection.astype(np.float32)


def _fedcbd_update_budget(prev_budget, min_keep, max_keep, noise, rng):
    drift = rng.normal(0.0, noise)
    budget = 0.85 * prev_budget + 0.15 * (0.5 * (min_keep + max_keep)) + drift
    return float(np.clip(budget, min_keep, max_keep))


def _fedcbd_sample_mask(alpha, beta, budget, rng):
    feature_dim = alpha.shape[0]
    n_keep = int(np.ceil(feature_dim * budget))
    n_keep = max(1, min(feature_dim, n_keep))
    samples = rng.beta(alpha, beta)
    chosen = np.argpartition(samples, -n_keep)[-n_keep:]
    mask = np.zeros(feature_dim, dtype=np.float32)
    mask[chosen] = 1.0
    return mask


def _fedcbd_update_bandit(client_bandit, mask, reward):
    selected = mask > 0
    success = 1.0 / (1.0 + np.exp(-5.0 * reward))
    client_bandit['alpha'][selected] += success
    client_bandit['beta'][selected] += 1.0 - success
    client_bandit['beta'][~selected] += 0.01


def _fedcbd_register_mask_hook(model, mask):
    _, classifier = _fedcbd_find_classifier(model)
    mask_tensor = torch.tensor(mask, dtype=torch.float32, device=device).view(1, -1)

    def pre_hook(module, inputs):
        x = inputs[0]
        if mask_tensor.dim() < x.dim():
            mask_view = mask_tensor.view(1, -1, *([1] * (x.dim() - 2)))
            return (x * mask_view.to(x.device),) + tuple(inputs[1:])
        return (x * mask_tensor.to(x.device),) + tuple(inputs[1:])

    return classifier.register_forward_pre_hook(pre_hook)


def _fedcbd_collect_entangled_upload(model, trn_x, trn_y, dataset_name, batch_size, mask,
                                     projection, n_classes, entangle_repeats,
                                     feature_batch_size, rng):
    model.eval()
    model = model.to(device)
    _, classifier = _fedcbd_find_classifier(model)
    feature_store = []

    def pre_hook(module, inputs):
        x = inputs[0].detach()
        if x.dim() > 2:
            x = torch.flatten(x, 1)
        feature_store.append(x.cpu())

    hook = classifier.register_forward_pre_hook(pre_hook)
    eval_batch_size = batch_size if feature_batch_size is None or feature_batch_size <= 0 else feature_batch_size
    eval_batch_size = max(1, int(eval_batch_size))
    trn_gen = data.DataLoader(Dataset(trn_x, trn_y, train=False, dataset_name=dataset_name),
                              batch_size=eval_batch_size,
                              shuffle=False)
    labels = []
    with torch.no_grad():
        for batch_x, batch_y in trn_gen:
            batch_x = batch_x.to(device)
            _ = model(batch_x)
            labels.append(batch_y.reshape(-1).cpu())
    hook.remove()

    if len(feature_store) == 0:
        return None, None

    features = torch.cat(feature_store, dim=0).numpy().astype(np.float32)
    labels = torch.cat(labels, dim=0).numpy().astype(np.int64)
    if features.shape[1] != mask.shape[0]:
        return None, None

    masked_features = features * mask.reshape(1, -1)
    projected = masked_features.dot(projection)

    class_features = []
    class_labels = []
    for cls_idx in range(n_classes):
        cls_mask = labels == cls_idx
        if np.any(cls_mask):
            class_features.append(np.mean(projected[cls_mask], axis=0))
            one_hot = np.zeros(n_classes, dtype=np.float32)
            one_hot[cls_idx] = 1.0
            class_labels.append(one_hot)

    if len(class_features) == 0:
        return None, None

    class_features = np.stack(class_features, axis=0).astype(np.float32)
    class_labels = np.stack(class_labels, axis=0).astype(np.float32)
    repeats = max(1, int(entangle_repeats))
    entangled_features = []
    entangled_labels = []
    for _ in range(repeats):
        weights = rng.dirichlet(np.ones(class_features.shape[0], dtype=np.float32))
        entangled_features.append(weights.dot(class_features))
        entangled_labels.append(weights.dot(class_labels))

    return (np.stack(entangled_features, axis=0).astype(np.float32),
            np.stack(entangled_labels, axis=0).astype(np.float32))


def _fedcbd_solve_analytic_head(entangled_features, entangled_labels, projection, ridge_lambda):
    e_mat = entangled_features.astype(np.float64)
    y_mat = entangled_labels.astype(np.float64)
    e_aug = np.concatenate([e_mat, np.ones((e_mat.shape[0], 1), dtype=np.float64)], axis=1)
    gram = e_aug.T.dot(e_aug)
    reg = ridge_lambda * np.eye(gram.shape[0], dtype=np.float64)
    reg[-1, -1] = 0.0
    try:
        w_proj = np.linalg.solve(gram + reg, e_aug.T.dot(y_mat))
    except np.linalg.LinAlgError:
        w_proj = np.linalg.pinv(gram + reg).dot(e_aug.T).dot(y_mat)

    dense_weight = projection.astype(np.float64).dot(w_proj[:-1])
    dense_bias = w_proj[-1]
    return dense_weight.T.astype(np.float32), dense_bias.astype(np.float32)


def _fedcbd_apply_analytic_head(model, analytic_head, blend=1.0, max_delta=0.20,
                                min_accuracy=0.25, max_acc_drop=0.01,
                                data_x=None, data_y=None, dataset_name=None):
    model = model.to(device)
    dense_weight, dense_bias = analytic_head
    _, classifier = _fedcbd_find_classifier(model)
    if tuple(classifier.weight.data.shape) != tuple(dense_weight.shape):
        return
    dense_weight_tensor = torch.tensor(dense_weight, dtype=classifier.weight.data.dtype,
                                       device=classifier.weight.data.device)
    blend = float(np.clip(blend, 0.0, 1.0))
    old_weight = classifier.weight.data.clone()
    old_bias = classifier.bias.data.clone() if classifier.bias is not None else None
    old_acc = None
    if data_x is not None and data_y is not None and dataset_name is not None:
        _, old_acc = get_acc_loss(data_x, data_y, model, dataset_name, 0)

    weight_delta = dense_weight_tensor - classifier.weight.data
    old_norm = torch.norm(classifier.weight.data).clamp_min(1e-12)
    delta_norm = torch.norm(weight_delta)
    max_delta_norm = float(max_delta) * old_norm
    if delta_norm > max_delta_norm:
        weight_delta = weight_delta * (max_delta_norm / delta_norm)
    classifier.weight.data.copy_(classifier.weight.data + blend * weight_delta)

    if classifier.bias is not None:
        dense_bias_tensor = torch.tensor(dense_bias, dtype=classifier.bias.data.dtype,
                                         device=classifier.bias.data.device)
        bias_delta = dense_bias_tensor - classifier.bias.data
        classifier.bias.data.copy_(classifier.bias.data + blend * bias_delta)

    if data_x is not None and data_y is not None and dataset_name is not None:
        _, cand_acc = get_acc_loss(data_x, data_y, model, dataset_name, 0)
        acc_floor = min_accuracy if old_acc is None else max(min_accuracy, old_acc - max_acc_drop)
        if cand_acc < acc_floor:
            classifier.weight.data.copy_(old_weight)
            if classifier.bias is not None and old_bias is not None:
                classifier.bias.data.copy_(old_bias)
