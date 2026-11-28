import torch


def train(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    n_samples = 0

    for inputs, labels in dataloader:  # inputs first, then labels
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size  # weight by batch size for a per-sample average
        correct += (outputs.argmax(1) == labels).sum().item()
        n_samples += batch_size

    accuracy = correct / n_samples
    return total_loss / n_samples, accuracy


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    n_samples = 0

    with torch.no_grad():
        for inputs, labels in dataloader:  # inputs first, then labels
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (outputs.argmax(1) == labels).sum().item()
            n_samples += batch_size

    accuracy = correct / n_samples
    return total_loss / n_samples, accuracy
