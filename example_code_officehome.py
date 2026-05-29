import torch
import numpy as np
import os
from PIL import Image

from utils_general import *
from Methods import *

# Dataset initialization
data_path = 'Folder/'  # The folder to save Data & Model

def load_officehome_leave_one_domain(data_path, test_domain, seed=20):
    """
    Load Office Home dataset with Leave-One-Domain-Out strategy.

    Uses cached preprocessed data if available, otherwise preprocesses and caches.

    Args:
        data_path: Base data path
        test_domain: Domain to use as test set (one of: 'Art', 'Clipart', 'Product', 'Real World')
        seed: Random seed for reproducibility

    Returns:
        data_obj: Modified DatasetObject with leave-one-domain-out splits
    """
    print(f"Loading Office Home dataset with test domain: {test_domain}")

    # Check for preprocessed cache file
    cache_file = os.path.join(data_path, "Data/officehome_preprocessed.npz")
    img_size = 224  # ViT-B/32 input size

    domains = ['Art', 'Clipart', 'Product', 'Real World']
    domain_to_idx = {domain: idx for idx, domain in enumerate(domains)}

    if test_domain not in domains:
        raise ValueError(f"test_domain must be one of {domains}, got {test_domain}")

    train_domains = [d for d in domains if d != test_domain]

    # Try to load from cache
    if os.path.exists(cache_file):
        print(f"Found preprocessed cache: {cache_file}")
        print("Loading preprocessed data...")
        data = np.load(cache_file, allow_pickle=True)

        all_images = data['images']
        all_labels = data['labels']
        all_domain_ids = data['domains']
        class_names = data['class_names'].tolist()

        # Verify img_size matches
        cached_img_size = int(data.get('img_size', 224))
        if cached_img_size != img_size:
            print(f"Warning: Cache has img_size={cached_img_size}, but current config uses {img_size}")
            print("Please delete the cache file and re-run to regenerate with new size:")
            print(f"  rm {cache_file}")
            return None

        print(f"Loaded {len(all_images)} preprocessed images from cache")

    else:
        print(f"No preprocessed cache found at {cache_file}")
        print("Preprocessing images and caching for future use...")

        root_dir = os.path.join(data_path, "Data/Raw/OfficeHomeDataset_10072016/")

        # Get all class names from the first domain
        first_domain_path = os.path.join(root_dir, domains[0])
        class_names = sorted([d for d in os.listdir(first_domain_path)
                             if os.path.isdir(os.path.join(first_domain_path, d))])
        class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}
        print(f"Found {len(class_names)} classes")

        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        all_images = []
        all_labels = []
        all_domain_ids = []

        # Process all 4 domains
        for domain_id, domain in enumerate(domains):
            domain_path = os.path.join(root_dir, domain)
            if not os.path.exists(domain_path):
                print(f"Warning: Domain path not found: {domain_path}")
                continue

            print(f"Processing domain: {domain}")
            domain_images = 0

            for class_name in sorted(os.listdir(domain_path)):
                class_path = os.path.join(domain_path, class_name)
                if os.path.isdir(class_path) and class_name in class_to_idx:
                    class_idx = class_to_idx[class_name]
                    for img_name in sorted(os.listdir(class_path)):
                        if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                            img_path = os.path.join(class_path, img_name)
                            try:
                                img = Image.open(img_path).convert('RGB')
                                img = img.resize((img_size, img_size), Image.LANCZOS)
                                img_array = np.array(img).astype(np.float32) / 255.0
                                img_array = (img_array - mean) / std
                                img_array = np.transpose(img_array, (2, 0, 1))
                                all_images.append(img_array)
                                all_labels.append(class_idx)
                                all_domain_ids.append(domain_id)
                                domain_images += 1
                            except Exception as e:
                                print(f"Error loading {img_path}: {e}")

            print(f"  {domain}: {domain_images} images")

        # Convert to numpy arrays
        all_images = np.array(all_images, dtype=np.float32)
        all_labels = np.array(all_labels, dtype=np.int64)
        all_domain_ids = np.array(all_domain_ids, dtype=np.int64)

        print(f"Total processed: {len(all_images)} images")

        # Save to cache
        print(f"Saving preprocessed data to cache: {cache_file}")
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        np.savez_compressed(
            cache_file,
            images=all_images,
            labels=all_labels,
            domains=all_domain_ids,
            class_names=np.array(class_names, dtype='U'),
            domain_names=np.array(domains, dtype='U'),
            img_size=img_size
        )
        print("Cache saved successfully!")

    # Split into train and test based on test_domain
    test_domain_idx = domain_to_idx[test_domain]
    train_mask = all_domain_ids != test_domain_idx
    test_mask = all_domain_ids == test_domain_idx

    trn_x = all_images[train_mask]
    trn_y = all_labels[train_mask].reshape(-1, 1)
    tst_x = all_images[test_mask]
    tst_y = all_labels[test_mask].reshape(-1, 1)

    # Map domain IDs to 0,1,2 for training domains only
    train_domain_ids_orig = all_domain_ids[train_mask]
    train_domain_ids_map = {orig_id: new_id for new_id, orig_id in enumerate(sorted(set(train_domain_ids_orig)))}
    trn_domain_ids = np.array([train_domain_ids_map[orig_id] for orig_id in train_domain_ids_orig])

    print(f"Train domains: {train_domains}")
    print(f"Test domain: {test_domain}")
    print(f"Train set: {len(trn_x)} images from {len(train_domains)} domains, {len(class_names)} classes")
    print(f"Test set: {len(tst_x)} images from {test_domain} domain, {len(class_names)} classes")

    # Create a custom data object
    class CustomDataObject:
        def __init__(self, trn_x, trn_y, tst_x, tst_y, name, n_classes, train_domains, trn_domain_ids):
            self.trn_x = trn_x
            self.trn_y = trn_y
            self.tst_x = tst_x
            self.tst_y = tst_y
            self.name = name
            self.clnt_x = None
            self.clnt_y = None
            self.channels = 3
            self.width = 224  # Changed to 224 for ViT-B/32
            self.height = 224  # Changed to 224 for ViT-B/32
            self.n_cls = n_classes  # Number of classes (65 for Office Home)
            self.dataset = 'officehome'
            self.train_domains = train_domains  # Store for client distribution
            self.trn_domain_ids = np.array(trn_domain_ids)  # Track domain for each training sample

    data_obj = CustomDataObject(trn_x, trn_y, tst_x, tst_y,
                                 f"officehome_LODO_{test_domain}_seed{seed}",
                                 n_classes=len(class_names),
                                 train_domains=train_domains,
                                 trn_domain_ids=trn_domain_ids)

    return data_obj


def distribute_data_to_clients(data_obj, n_client, mode='domain_as_client', clients_per_domain=10, seed=20):
    """
    Distribute training data to clients.

    Args:
        data_obj: Data object with trn_x, trn_y
        n_client: Total number of clients (only used in mode='domain_as_client')
        mode: 'domain_as_client' or 'domain_split'
            - 'domain_as_client': Each domain = 1 client (n_client should be 3)
            - 'domain_split': Each domain split into clients_per_domain clients
        clients_per_domain: Number of clients per domain (only used in mode='domain_split')
        seed: Random seed
    """
    np.random.seed(seed)

    trn_x = data_obj.trn_x
    trn_y = data_obj.trn_y
    trn_domain_ids = data_obj.trn_domain_ids  # Use domain IDs instead of labels

    # Get unique domain IDs (should be 0, 1, 2 for 3 training domains)
    domain_ids = np.unique(trn_domain_ids)
    n_domains = len(domain_ids)

    if mode == 'domain_as_client':
        # Mode 1: Each domain = 1 client
        if n_client != n_domains:
            print(f"Warning: n_client={n_client} != n_domains={n_domains}, using n_domains={n_domains}")
        n_client = n_domains

        clnt_x = []
        clnt_y = []

        for domain_id in domain_ids:
            mask = (trn_domain_ids == domain_id)
            domain_x = trn_x[mask]
            domain_y = trn_y[mask]
            clnt_x.append(domain_x)
            clnt_y.append(domain_y)

        data_obj.clnt_x = np.array(clnt_x, dtype=object)
        data_obj.clnt_y = np.array(clnt_y, dtype=object)
        data_obj.n_client = n_client

    elif mode == 'domain_split':
        # Mode 2: Each domain split into clients_per_domain clients
        n_client = n_domains * clients_per_domain

        clnt_x = []
        clnt_y = []

        for domain_id in domain_ids:
            mask = (trn_domain_ids == domain_id)
            domain_x = trn_x[mask]
            domain_y = trn_y[mask]

            # Shuffle and split
            n_samples = len(domain_x)
            indices = np.random.permutation(n_samples)
            domain_x = domain_x[indices]
            domain_y = domain_y[indices]

            # Split into clients_per_domain clients
            samples_per_client = n_samples // clients_per_domain

            for i in range(clients_per_domain):
                start_idx = i * samples_per_client
                if i == clients_per_domain - 1:
                    # Last client gets remaining samples
                    end_idx = n_samples
                else:
                    end_idx = (i + 1) * samples_per_client

                clnt_x.append(domain_x[start_idx:end_idx])
                clnt_y.append(domain_y[start_idx:end_idx])

        data_obj.clnt_x = np.array(clnt_x, dtype=object)
        data_obj.clnt_y = np.array(clnt_y, dtype=object)
        data_obj.n_client = n_client

    else:
        raise ValueError(f"Unknown mode: {mode}")

    print(f"Data distributed to {n_client} clients in mode '{mode}'")
    for i, (cx, cy) in enumerate(zip(data_obj.clnt_x, data_obj.clnt_y)):
        # Determine which domain this client belongs to
        if mode == 'domain_as_client':
            domain_id = i
        else:  # domain_split
            domain_id = i // clients_per_domain
        print(f"  Client {i}: {len(cx)} samples, from domain {data_obj.train_domains[domain_id]}")

    return data_obj


if __name__ == '__main__':

    # ========== Leave-One-Domain-Out Configuration ==========
    # Choose which domain to use as test set: 'Art', 'Clipart', 'Product', 'Real World'
    TEST_DOMAIN = 'Art'

    # ========== Training Mode Configuration ==========
    # Choose training mode:
    # - 'domain_as_client': Each training domain = 1 client (3 clients total), all participate every round
    # - 'domain_split': Each training domain split into 10 clients (30 clients total), 20% participate per round
    TRAINING_MODE = 'domain_split'  # Options: 'domain_as_client', 'domain_split'

    # ========== Load Data with Leave-One-Domain-Out ==========
    data_obj = load_officehome_leave_one_domain(
        data_path=data_path,
        test_domain=TEST_DOMAIN,
        seed=20
    )

    # ========== Distribute Data to Clients ==========
    if TRAINING_MODE == 'domain_as_client':
        # Mode 1: 3 domains = 3 clients, all participate every round
        n_client = 3
        act_prob = 1.0  # All clients participate every round
        data_obj = distribute_data_to_clients(data_obj, n_client, mode='domain_as_client', seed=20)
    elif TRAINING_MODE == 'domain_split':
        # Mode 2: Each domain split into 10 clients = 30 clients total, 20% participate per round
        n_client = 30
        act_prob = 0.2  # 20% of clients participate per round
        data_obj = distribute_data_to_clients(data_obj, n_client, mode='domain_split', clients_per_domain=10, seed=20)
    else:
        raise ValueError(f"Unknown TRAINING_MODE: {TRAINING_MODE}")

    # ========== Model Configuration ==========
    model_name = 'ViT_B32_65'  # Changed to ViT-B/32 for Office Home (65 classes) - requires 224x224 input

    # ========== Common Hyperparameters (same as CIFAR10) ==========
    com_amount = 100  # Number of communication rounds
    save_period = 100
    weight_decay = 1e-5
    batch_size = 50
    lr_decay_per_round = 0.998  # No learning rate decay (keep 0.001 constant)

    epoch = 5
    alpha_coef = 0.01
    rho = 0.01
    learning_rate = 0.0001
    print_per = 3
    beta = 0.1

    suffix = f"{model_name}_LODO_{TEST_DOMAIN}_{TRAINING_MODE}"

    # ========== Model Initialization ==========
    model_func = lambda: client_model(model_name)
    init_model = model_func()

    # Initialize the model with a random seed or load from saved initial model
    torch.manual_seed(37)
    model_path = '%sModel/%s/%s_init_mdl.pt' % (data_path, data_obj.name, model_name)

    if not os.path.exists(model_path):
        if not os.path.exists('%sModel/%s/' % (data_path, data_obj.name)):
            print("Create a new directory")
            os.makedirs('%sModel/%s/' % (data_path, data_obj.name))
        torch.save(init_model.state_dict(), model_path)
        print(f"Saved initial model to {model_path}")
    else:
        # Load model
        init_model.load_state_dict(torch.load(model_path))
        print(f"Loaded initial model from {model_path}")

    # ========== Training Methods ==========

    print('========== FedAvg ==========')
    [fed_mdls_sel, tst_perf_sel] = train_FedAvg(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== FedDC ==========')
    n_data_per_client = sum(len(cx) for cx in data_obj.clnt_x) / n_client
    n_iter_per_epoch = np.ceil(n_data_per_client / batch_size)
    n_minibatch = (epoch * n_iter_per_epoch).astype(np.int64)

    [avg_cld_mdls, tst_cur_cld_perf] = train_FedDC(
        data_obj=data_obj, act_prob=act_prob, n_minibatch=n_minibatch,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, alpha_coef=alpha_coef,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== FedSpeed ==========')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedSpeed(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model,
        alpha_coef=alpha_coef, rho=rho, sch_step=1, sch_gamma=1,
        save_period=save_period, suffix=suffix, trial=False,
        data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== FedSMOO ==========')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedSMOO(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model,
        alpha_coef=alpha_coef, rho=rho, sch_step=1, sch_gamma=1,
        save_period=save_period, suffix=suffix, trial=False,
        data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== FedDyn ==========')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedDyn(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, alpha_coef=alpha_coef,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== SCAFFOLD ==========')
    [fed_mdls_sel, tst_perf_sel] = train_SCAFFOLD(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, n_minibatch=n_minibatch,
        com_amount=com_amount, print_per=n_minibatch // 2, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== FedLESAM_D ==========')
    [fed_mdls_sel, tst_perf_sel] = train_FedLESAM_D(
        data_obj=data_obj, act_prob=act_prob, rho=0.1,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, sch_step=1, sch_gamma=1,
        save_period=save_period, alpha_coef=alpha_coef, suffix=suffix, trial=False,
        data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== FedGamma ==========')
    [fed_mdls_sel, tst_perf_sel] = train_FedGamma(
        data_obj=data_obj, act_prob=act_prob, learning_rate=learning_rate,
        rho=rho, epoch=epoch, batch_size=batch_size, n_minibatch=n_minibatch,
        com_amount=com_amount, print_per=n_minibatch // 2, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, sch_step=1, sch_gamma=1,
        save_period=save_period, suffix=suffix, trial=False, data_path=data_path,
        lr_decay_per_round=lr_decay_per_round)

    print('========== A_FedPD ==========')
    [avg_cld_mdls, tst_cur_cld_perf] = train_A_FedPD(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, alpha_coef=alpha_coef, rho=rho,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== A_FedPD_SGD ==========')
    [avg_cld_mdls, tst_cur_cld_perf] = train_A_FedPD_SGD(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, alpha_coef=alpha_coef, rho=rho,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== FedCVC ==========')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedCVC(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch, beta=beta,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, alpha_coef=alpha_coef, rho=rho,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== FedCVC_SGD ==========')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedCVC_SGD(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch, beta=beta,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, alpha_coef=alpha_coef, rho=rho,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

    print('========== FedGloss ==========')
    [avg_cld_mdls, tst_cur_cld_perf] = train_FedGloss(
        data_obj=data_obj, act_prob=act_prob,
        learning_rate=learning_rate, batch_size=batch_size, epoch=epoch,
        com_amount=com_amount, print_per=print_per, weight_decay=weight_decay,
        model_func=model_func, init_model=init_model, rho=rho, rho_l=0.05, eta=0.01, beta=beta,
        sch_step=1, sch_gamma=1, save_period=save_period, suffix=suffix,
        trial=False, data_path=data_path, lr_decay_per_round=lr_decay_per_round)

