"""Training entrypoint (Hydra).

    uv run python scripts/train.py data=pusht model=lewm_vit objective=jepa_mse regularizer=sigreg
"""

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from wm.engine.trainer import train


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    train(cfg, out_dir=HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()
