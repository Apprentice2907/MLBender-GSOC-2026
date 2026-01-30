import os
import sys
from dataset import CustomTrainLoaderLHC
from maf import MAF
import torch

DATASET_PATH = 'Datasets/events_anomalydetection_tiny_table.h5'


def train(model, dataloader, optimizer, epoch, n_epochs, log_interval=100, device='cpu'):
    for i, data in enumerate(dataloader):
        model.train()
        x, y = data[0], None
        x = x.view(x.shape[0], -1).to(device)

        loss = - model.log_prob(x, y).mean(0)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % log_interval == 0:
            print(
                f'epoch {epoch} / {n_epochs}, step {i}/{len(dataloader)}, loss {loss.item():.4f}'
            )


if __name__ == '__main__':

    if not os.path.exists(DATASET_PATH):
        print(
            f"\n[ERROR] Dataset not found: {DATASET_PATH}\n\n"
            "This project requires the anomaly detection dataset.\n\n"
            "Please download the dataset and place it inside the `Datasets/` directory.\n"
            "See README.md for dataset download and setup instructions.\n"
        )
        sys.exit(1)

    model = MAF(1, 2100, 16, 1)
    n_epochs = 2
    dl = CustomTrainLoaderLHC(DATASET_PATH)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-6)

    for epoch in range(n_epochs):
        train(model, dl, optimizer, epoch + 1, n_epochs, 2)
