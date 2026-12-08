from lightning.pytorch import Trainer, seed_everything

from examples.visudo.data.generation import create_loader
from examples.visudo.model import build_setup
from rebayes.core import Conduit


def main(grid_size: int = 4):
    seed_everything(42)

    setup = build_setup(grid_size)

    conduit = Conduit(setup["nelbo"], metric={"accuracy": setup["accuracy"]})

    trainer = Trainer(
        max_epochs=100,
        accelerator="gpu",
        devices=1,
        gradient_clip_val=0.3,
        gradient_clip_algorithm="norm",
    )

    train_loader, val_loader, test_loader = create_loader(grid_size)

    trainer.fit(conduit, train_dataloaders=train_loader, val_dataloaders=val_loader)
    trainer.test(conduit, dataloaders=test_loader)


if __name__ == "__main__":
    main()
