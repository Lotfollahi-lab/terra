import os
import torch

import logging

#import torch.multiprocessing as mp
import torch.distributed as dist
from terra.training import train
from terra.datasets.prefetch import logger as prefetch_logger
from terra.datasets.utils import prepare_dataset
from terra.utils.config import create_params_from_YAML_wandb_config
import wandb
import sys
# Add the root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import argparse
import time
import importlib
import warnings
from datetime import datetime
from datetime import timedelta
import random
from socket import gethostname

warnings.filterwarnings("ignore")
# logger
logger = logging.getLogger(__name__)

# ==========================

# Function to retrieve and log distributed environment variables
def get_distributed_info():
    """
    Retrieves distributed training environment variables and logs them.

    Returns
    -------
    tuple
        (WORLD_RANK, LOCAL_RANK, WORLD_SIZE)
    """
    # One chain, most specific launcher first. The SLURM branch used to come
    # first as a separate `if`: with plain srun (no torchrun/mpirun) it fell
    # through to sys.exit below, and under mpirun in a SLURM allocation it
    # required WORLD_SIZE. torchrun under srun sets SLURM_PROCID per node,
    # so torchrun's variables take precedence (as before).
    if "LOCAL_RANK" in os.environ:
        # Environment variables set by torch.distributed.launch or
        # torchrun
        LOCAL_RANK = int(os.environ["LOCAL_RANK"])
        WORLD_SIZE = int(os.environ["WORLD_SIZE"])
        WORLD_RANK = int(os.environ["RANK"])
    elif "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
        # Environment variables set by mpirun
        LOCAL_RANK = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
        WORLD_SIZE = int(os.environ["OMPI_COMM_WORLD_SIZE"])
        WORLD_RANK = int(os.environ["OMPI_COMM_WORLD_RANK"])
    elif "SLURM_PROCID" in os.environ:
        # One srun task per process (srun sets SLURM_NTASKS, not WORLD_SIZE)
        WORLD_RANK = int(os.environ["SLURM_PROCID"])
        WORLD_SIZE = int(os.environ.get("WORLD_SIZE",
                                        os.environ["SLURM_NTASKS"]))
        GPUS_PER_NODE = int(os.environ["SLURM_GPUS_ON_NODE"])
        assert GPUS_PER_NODE == torch.cuda.device_count()
        logger.info(f"Hello from rank {WORLD_RANK} of {WORLD_SIZE} on {gethostname()} where there are" \
            f" {GPUS_PER_NODE} allocated GPUs per node.")
        LOCAL_RANK = WORLD_RANK - GPUS_PER_NODE * (WORLD_RANK // GPUS_PER_NODE)
    else:
        import sys
        sys.exit("Can't find the environment variables for local rank")

    # Log the ranks
    logger.info(f"World rank: {WORLD_RANK}, Local rank: {LOCAL_RANK}, World size: {WORLD_SIZE}")

    return WORLD_RANK, LOCAL_RANK, WORLD_SIZE


def setup_for_distributed(is_master):
    """
    This function disables printing when not in master process
    """
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def main():
    # Retrieve distributed environment variables
    WORLD_RANK, LOCAL_RANK, WORLD_SIZE = get_distributed_info()

    # Argument parsing
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--backend",
        type=str,
        help="Backend for distributed training.",
        default="nccl",
        choices=["nccl", "gloo", "mpi"],
    )
    parser.add_argument(
        '--fname', 
        type=str, 
        default='configs.yaml',
        help='Name of the config file to load.',
    )

    args = parser.parse_args()
    backend = args.backend
    experiment_name = os.environ.get('EXPERIMENT_NAME')
    run_name = os.environ.get('RUN_NAME')
    run_id = f"{experiment_name}_{run_name}"

    params = create_params_from_YAML_wandb_config(
        args.fname,
        logger)
    logger.info(f'Called with params from {args.fname}.')
    logger.info(f'Params: {params}.')
    # Resuming needs the run's folder: without state.folder_path every launch
    # writes to a new timestamped folder, which holds no checkpoint
    state = params.get('state') or {}
    if state.get('load_checkpoint') and not state.get('folder_path'):
        raise ValueError(
            "state.load_checkpoint is set, but state.folder_path is not. Set "
            "state.folder_path to the folder of the run to resume: without "
            "it, every launch writes to a new timestamped folder.")
    if WORLD_RANK==0:
        # WANDB_MODE (e.g. 'offline' or 'disabled') is honoured; init
        # arguments override the environment, so it is passed on here
        wandb.init(
            settings=wandb.Settings(init_timeout=120),
            project='terra-pretraining',
            id=run_id,
            resume="allow",
            group="multi_node_training",
            mode=os.environ.get('WANDB_MODE', 'online'))
        # Relative to the working directory of the launch (state.folder_path
        # sets the run folder explicitly)
        artifact_folder_path = os.path.abspath(
            '../terra-reproducibility/artifacts')
        current_timestamp = (
            datetime.now().strftime("%d%m%Y_%H%M%S") +
            f"_{datetime.now().microsecond // 1000:03d}")
        logger.info(f'Run timestamp: {current_timestamp}.')
        if not wandb.run.resumed:
            wandb.config.run_timestamp = current_timestamp
        if params['state']['folder_path'] is None:
            folder_path = os.path.join(artifact_folder_path,
                                       params['data']['dataset_name'],
                                       current_timestamp)
        else:
            folder_path = params['state']['folder_path']
        logger.info(f'Run folder: {os.path.abspath(folder_path)}.')
    else:
        folder_path=None

    # Set multiprocessing start method
    #try:
    #    mp.set_start_method("spawn", force=True)
    #except RuntimeError as e:
    #    logger.info(f"Multiprocessing start method unchanged: {e}")

    torch.cuda.set_device(LOCAL_RANK)

    # Initialize the distributed backend
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        rank=WORLD_RANK,
        world_size=WORLD_SIZE,
    )

    dist.barrier()
    setup_for_distributed(LOCAL_RANK == 0)
    # Every rank runs the start-up passes over the data (prepare_dataset,
    # the cell datasets). Their progress is logged by the first rank of each
    # node only (the ranks of a node read the same pages through its page
    # cache); the other ranks log the warnings of these passes
    if LOCAL_RANK > 0:
        prefetch_logger.setLevel(logging.WARNING)

    train_dataset, _, _ = prepare_dataset(params, train_mode=True)
    train(params,
          train_dataset,
          save_folder_path=folder_path,
          LOCAL_RANK=LOCAL_RANK,
          WORLD_RANK=WORLD_RANK)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Log Torch Version
    logger.debug(f"torch.__version__: {torch.__version__}")
    # Log torch CUDA version
    logger.debug(f"torch.version.cuda: {torch.version.cuda}")
    # Log torch nccl version
    try:
        nccl_version = torch.cuda.nccl.version()
    except AttributeError:
        nccl_version = "NCCL not available."
    logger.debug(f"torch.cuda.nccl.version(): {nccl_version}")
    # Log visible CUDA devices
    logger.debug(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    logger.debug(f"torch.cuda.device_count(): {torch.cuda.device_count()}")

    # Set additional environment variables. TORCH_DISTRIBUTED_DEBUG=DETAIL
    # (consistency checks on every collective, slow) is opt-in: set it in the
    # job environment; it was forced here, overriding any value given.
    os.environ["TORCH_CPP_LOG_LEVEL"] = "INFO"

    # Start the main function
    main()