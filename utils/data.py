import torch
from torch.utils.data import DataLoader, random_split
from torchtext.datasets import AG_NEWS
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator


def yield_tokens(data_iter, tokenizer):
    for _, text in data_iter:
        yield tokenizer(text)


def build_vocab(data_iter, tokenizer):
    vocab = build_vocab_from_iterator(
        yield_tokens(data_iter, tokenizer),
        specials=["<pad>", "<unk>"],
    )
    vocab.set_default_index(vocab["<unk>"])
    return vocab


def make_collate(vocab, tokenizer, max_len):
    pad_idx = vocab["<pad>"]

    def collate_batch(batch):
        texts, labels = [], []
        for label, text in batch:
            ids = vocab(tokenizer(text))[:max_len]
            ids = ids + [pad_idx] * (max_len - len(ids))
            texts.append(torch.tensor(ids))
            labels.append(label - 1)  # AG News labels are 1..4; shift to 0..3
        return torch.stack(texts), torch.tensor(labels)

    return collate_batch


def build_dataset(batch_size, max_len, seed=0, val_size=6000):
    tokenizer = get_tokenizer("basic_english")
    train_iter, test_iter = AG_NEWS()
    train_list = list(train_iter)

    # Split the training data into train/validation before building the vocab,
    # so validation text never leaks into the vocabulary. The official AG News
    # test set stays untouched and is evaluated exactly once, after training.
    split_generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        train_list, [len(train_list) - val_size, val_size], generator=split_generator
    )

    vocab = build_vocab(train_subset, tokenizer)
    collate_batch = make_collate(vocab, tokenizer, max_len)

    shuffle_generator = torch.Generator().manual_seed(seed + 1)
    train_dataloader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        generator=shuffle_generator,
    )
    val_dataloader = DataLoader(val_subset, batch_size=batch_size, collate_fn=collate_batch)
    test_dataloader = DataLoader(list(test_iter), batch_size=batch_size, collate_fn=collate_batch)

    return train_dataloader, val_dataloader, test_dataloader, len(vocab), vocab["<pad>"]
