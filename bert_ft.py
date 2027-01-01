"""Train SentenceBert on matched and mismatched reasoning triples."""
import math
import torch
from torch.utils.data import DataLoader, Dataset

from reqa import read_frame, results_parser


class SentenceBert(torch.nn.Module):
    def __init__(self, bert_model_name="bert-base-uncased", output_dim=100):
        super().__init__()
        from transformers import BertModel
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.linear = torch.nn.Linear(self.bert.config.hidden_size, output_dim)
        self.output_dim = output_dim

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.linear(outputs.last_hidden_state[:, 0, :])


def contrastive_loss(question, reason, answer, labels, margin=1.0):
    """Attract matched triples and penalize mismatches within the margin."""
    q, r, a = (torch.nn.functional.normalize(v, dim=-1) for v in (question, reason, answer))
    distance = ((q - r).norm(dim=-1) + (r - a).norm(dim=-1)) / 2
    if distance.shape != labels.shape:
        raise ValueError("Expected one label per triple")
    losses = torch.where(labels == 1, distance.square(), torch.relu(margin - distance).square())
    return losses.mean()


class TripleDataset(Dataset):
    def __init__(self, path):
        df = read_frame(path)
        if df.empty or not df["label"].isin(["0", "1"]).all():
            raise ValueError(f"{path}: expected nonempty triples with binary labels")
        self.triples = list(df[["Q", "R", "A", "label"]].itertuples(index=False, name=None))

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, index):
        q, r, a, label = self.triples[index]
        return q, r, a, int(label)


def encode(model, tokenizer, texts, device):
    inputs = tokenizer(list(texts), padding=True, truncation=True, max_length=128,
                       return_token_type_ids=False, return_tensors="pt")
    return model(**{k: v.to(device) for k, v in inputs.items()})


def run_epoch(model, tokenizer, loader, device, optimizer=None, scheduler=None):
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for queries, reasons, answers, labels in loader:
            if optimizer is not None:
                optimizer.zero_grad()
            embeddings = [encode(model, tokenizer, texts, device)
                          for texts in (queries, reasons, answers)]
            loss = contrastive_loss(*embeddings, labels.to(device))
            if optimizer is not None:
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            total += loss.item() * len(labels)
    return total / len(loader.dataset)


def main(argv=None):
    from transformers import BertTokenizer
    parser = results_parser(__doc__)
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-2)
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("Expected a positive epoch count")
    torch.manual_seed(args.seed)
    train, val = [
        DataLoader(TripleDataset(args.result_dir / f"output_{split}_results.csv"),
                   batch_size=args.batch_size, shuffle=split == "train")
        for split in ("train", "val")
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(args.model)
    model = SentenceBert(args.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(train))
    best = float("inf")
    for epoch in range(args.epochs):
        train_loss = run_epoch(model, tokenizer, train, device, optimizer, scheduler)
        val_loss = run_epoch(model, tokenizer, val, device)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise ValueError("Non-finite loss during sentence encoder training")
        print(f"Epoch {epoch+1}: train {train_loss:.4f} val {val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), args.result_dir / "sentence_bert_best_model.pth")
        elif epoch - best_epoch >= 3:
            break


if __name__ == "__main__":
    main()
